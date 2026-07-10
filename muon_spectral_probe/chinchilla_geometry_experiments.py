import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
import bpe_scaling_threshold as base


SCALE_MODEL_CONFIGS = {
    'xsmall': base.ModelConfig('xsmall', n_layer=2, n_head=2, n_embd=48, batch_size=128),
    'small1': base.ModelConfig('small1', n_layer=2, n_head=4, n_embd=64, batch_size=128),
    'small2': base.ModelConfig('small2', n_layer=3, n_head=4, n_embd=96, batch_size=128),
    'medium1': base.ModelConfig('medium1', n_layer=4, n_head=4, n_embd=128, batch_size=128),
    'medium2': base.ModelConfig('medium2', n_layer=6, n_head=6, n_embd=192, batch_size=96),
}

DATA_SCALE_LENGTHS = [131_072, 262_144, 524_288, 1_048_576, None]
DATA_SCALE_NAMES = ['data_128k', 'data_256k', 'data_512k', 'data_1m', 'data_full']


def clone_args(args, outdir, steps):
    return SimpleNamespace(
        outdir=str(outdir),
        vocab_size=args.vocab_size,
        datasets='',
        model_sizes='',
        seeds=args.seeds,
        steps=int(steps),
        block_size=args.block_size,
        adam_lr=args.adam_lr,
        muon_lr=args.muon_lr,
        fallback_adam_lr=args.fallback_adam_lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        log_every=args.log_every,
        eval_batches=args.eval_batches,
        data_metric_chunks=args.data_metric_chunks,
        summarize_only=False,
    )


def prepare_tokenizer_and_data(outdir, vocab_size):
    text_paths = base.ensure_text_files(outdir)
    tokenizer, tok_dir = base.train_or_load_tokenizer(outdir, text_paths, vocab_size)
    token_paths, token_meta = base.encode_or_load(outdir, tokenizer, text_paths)
    return tokenizer, token_paths, token_meta


def model_param_count(cfg, vocab_size, block_size):
    model = base.TinyGPT(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
    )
    return base.count_params(model)


def chinchilla_steps(cfg, vocab_size, block_size, target_d_per_n):
    n_params = model_param_count(cfg, vocab_size, block_size)
    tokens_per_step = cfg.batch_size * block_size
    steps = math.ceil(float(target_d_per_n) * n_params / tokens_per_step)
    return int(steps), int(n_params), int(steps * tokens_per_step)


def save_token_variant(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        np.save(path, np.asarray(arr, dtype=np.uint16 if arr.max() <= 65535 else np.int32))
    return path


def make_data_scale_variants(outdir, token_paths):
    arr = np.load(token_paths['mixed_large'], mmap_mode='r')
    variant_dir = outdir / 'data_scale_variants'
    paths = {}
    meta = {}
    for name, requested in zip(DATA_SCALE_NAMES, DATA_SCALE_LENGTHS):
        length = len(arr) if requested is None else min(int(requested), len(arr))
        usable = max(256, length)
        p = variant_dir / f'{name}.npy'
        save_token_variant(p, np.asarray(arr[:usable]))
        paths[name] = p
        meta[name] = {'source': 'mixed_large_prefix', 'unique_tokens': int(usable)}
    return paths, meta


def block_histograms(blocks, vocab_size):
    X = np.zeros((len(blocks), vocab_size), dtype=np.float32)
    for i, block in enumerate(blocks):
        valid = block[(block >= 0) & (block < vocab_size)]
        if len(valid):
            X[i] = np.bincount(valid, minlength=vocab_size).astype(np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    return X / norms


def make_balanced_isotropic_variant(arr, vocab_size, block_size, seed, n_clusters=32):
    rng = np.random.default_rng(seed)
    usable = (len(arr) // block_size) * block_size
    blocks = np.asarray(arr[:usable]).reshape(-1, block_size)
    X = block_histograms(blocks, vocab_size)
    Xc = X - X.mean(axis=0, keepdims=True)
    k = min(n_clusters, max(2, len(blocks) // 8))
    km = MiniBatchKMeans(n_clusters=k, batch_size=512, n_init=3, random_state=seed)
    labels = km.fit_predict(Xc)
    per_cluster = int(math.ceil(len(blocks) / k))
    selected = []
    for c in rng.permutation(k):
        idx = np.flatnonzero(labels == c)
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, size=per_cluster, replace=len(idx) < per_cluster)
        selected.extend(chosen.tolist())
    if len(selected) < len(blocks):
        extra = rng.choice(np.arange(len(blocks)), size=len(blocks) - len(selected), replace=True)
        selected.extend(extra.tolist())
    selected = np.asarray(selected[:len(blocks)])
    rng.shuffle(selected)
    return blocks[selected].reshape(-1)


def make_pc1_anisotropic_variant(arr, vocab_size, block_size, seed, top_fraction=0.15):
    rng = np.random.default_rng(seed)
    usable = (len(arr) // block_size) * block_size
    blocks = np.asarray(arr[:usable]).reshape(-1, block_size)
    X = block_histograms(blocks, vocab_size)
    Xc = X - X.mean(axis=0, keepdims=True)
    svd = TruncatedSVD(n_components=3, random_state=seed)
    scores = svd.fit_transform(Xc)[:, 0]
    thr = np.quantile(scores, 1.0 - top_fraction)
    pool = np.flatnonzero(scores >= thr)
    if len(pool) < 4:
        pool = np.argsort(scores)[-max(4, len(blocks) // 10):]
    selected = rng.choice(pool, size=len(blocks), replace=True)
    return blocks[selected].reshape(-1)


def make_geometry_variants(outdir, token_paths, vocab_size, block_size, seed):
    variant_dir = outdir / 'geometry_variants'
    variant_dir.mkdir(parents=True, exist_ok=True)
    wiki = np.load(token_paths['wiki_small'], mmap_mode='r')
    mixed = np.load(token_paths['mixed_large'], mmap_mode='r')

    specs = {}
    specs['wiki_small_original'] = np.asarray(wiki)
    specs['wiki_small_isotropic_balanced'] = make_balanced_isotropic_variant(wiki, vocab_size, block_size, seed=seed)
    specs['mixed_large_original'] = np.asarray(mixed)
    specs['mixed_large_anisotropic_pc1'] = make_pc1_anisotropic_variant(mixed, vocab_size, block_size, seed=seed)

    paths = {}
    meta = {}
    for name, arr in specs.items():
        p = variant_dir / f'{name}.npy'
        save_token_variant(p, arr)
        paths[name] = p
        meta[name] = {'unique_tokens': int(len(arr))}
    return paths, meta


def completed_runs(log_path):
    if not log_path.exists():
        return {}
    df = pd.read_csv(log_path)
    out = {}
    if len(df) == 0:
        return out
    keys = ['dataset', 'model_size', 'optimizer', 'seed']
    for key, g in df.groupby(keys):
        out[key] = int(g['step'].max())
    return out


def run_specs(outdir, specs, token_paths, vocab_size, cli_args, device, token_meta=None):
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = outdir / 'bpe_scaling_logs.csv'
    rows = []
    if log_path.exists():
        rows = pd.read_csv(log_path).to_dict('records')
    done = completed_runs(log_path)

    metric_cache = {}
    for spec in specs:
        d = spec['dataset']
        if d not in metric_cache:
            print(f'Computing data metrics for {d}', flush=True)
            metric_cache[d] = base.token_data_metrics(
                token_paths[d],
                vocab_size,
                cli_args.block_size,
                max_chunks=cli_args.data_metric_chunks,
                device=device.type,
            )

    for spec in specs:
        cfg = spec['cfg']
        run_args = clone_args(cli_args, outdir, spec['steps'])
        for seed in spec['seeds']:
            for opt_name in ['adamw', 'muon']:
                key = (spec['dataset'], cfg.name, opt_name, int(seed))
                if done.get(key, -1) >= spec['steps']:
                    print(f'SKIP completed {key}', flush=True)
                    continue
                print(f"RUN dataset={spec['dataset']} size={cfg.name} opt={opt_name} seed={seed} steps={spec['steps']}", flush=True)
                part = base.run_one(
                    spec['dataset'],
                    token_paths[spec['dataset']],
                    metric_cache[spec['dataset']],
                    cfg,
                    opt_name,
                    int(seed),
                    run_args,
                    device,
                    vocab_size,
                )
                for r in part:
                    r.update(spec['extra'])
                    r['target_d_per_n'] = cli_args.target_d_per_n
                    r['planned_steps'] = spec['steps']
                    r['trained_tokens'] = int(spec['steps'] * cfg.batch_size * cli_args.block_size)
                    r['trained_tokens_per_param'] = float(r['trained_tokens'] / r['n_params'])
                    if token_meta and spec['dataset'] in token_meta:
                        r['unique_tokens'] = int(token_meta[spec['dataset']].get('unique_tokens', token_meta[spec['dataset']].get('tokens', -1)))
                        r['unique_tokens_per_param'] = float(r['unique_tokens'] / r['n_params'])
                rows.extend(part)
                pd.DataFrame(rows).to_csv(log_path, index=False)
    pd.DataFrame(rows).to_csv(log_path, index=False)
    (outdir / 'config.json').write_text(json.dumps(vars(cli_args), indent=2))
    return summarize_extended(outdir)


def summarize_extended(outdir):
    reg, corr, th = base.summarize(outdir)
    logs = pd.read_csv(outdir / 'bpe_scaling_logs.csv')
    final = logs.sort_values('step').groupby(['dataset', 'model_size', 'optimizer', 'seed'], as_index=False).tail(1)
    final.to_csv(outdir / 'final_rows_extended.csv', index=False)

    wide = final.pivot_table(index=['dataset', 'model_size', 'seed'], columns='optimizer', values='val_loss').reset_index()
    wide['muon_advantage_loss'] = wide['adamw'] - wide['muon']
    wide['muon_advantage_pct'] = (wide['adamw'] / wide['muon'] - 1) * 100
    meta_cols = [
        'dataset', 'model_size', 'seed', 'n_params', 'trained_tokens', 'trained_tokens_per_param',
        'unique_tokens', 'unique_tokens_per_param', 'experiment', 'scale_axis', 'intervention',
        'data_erank_norm', 'data_svd_entropy', 'data_slope', 'data_top10_energy',
    ]
    existing = [c for c in meta_cols if c in final.columns]
    meta = final[final.optimizer == 'adamw'][existing].drop_duplicates(['dataset', 'model_size', 'seed'])
    wide = wide.merge(meta, on=['dataset', 'model_size', 'seed'], how='left')
    wide.to_csv(outdir / 'advantage_table_extended.csv', index=False)

    group_cols = [c for c in ['experiment', 'scale_axis', 'intervention', 'dataset', 'model_size'] if c in wide.columns]
    agg = wide.groupby(group_cols, dropna=False).agg(
        n=('muon_advantage_loss', 'size'),
        n_params=('n_params', 'mean'),
        trained_tokens=('trained_tokens', 'mean'),
        trained_tokens_per_param=('trained_tokens_per_param', 'mean'),
        unique_tokens=('unique_tokens', 'mean'),
        unique_tokens_per_param=('unique_tokens_per_param', 'mean'),
        data_erank_norm=('data_erank_norm', 'mean'),
        data_slope=('data_slope', 'mean'),
        data_top10_energy=('data_top10_energy', 'mean'),
        adamw_val_loss=('adamw', 'mean'),
        muon_val_loss=('muon', 'mean'),
        muon_advantage_loss=('muon_advantage_loss', 'mean'),
        muon_advantage_pct=('muon_advantage_pct', 'mean'),
    ).reset_index()
    agg.to_csv(outdir / 'aggregate_extended.csv', index=False)

    if 'unique_tokens' in wide.columns and wide['unique_tokens'].notna().any():
        plt.figure(figsize=(8, 5))
        for label, g in wide.groupby('model_size'):
            plt.scatter(g['unique_tokens'], g['muon_advantage_loss'], label=label, s=60)
        plt.axhline(0, color='black', linewidth=1)
        plt.xscale('log')
        plt.xlabel('unique tokens in data variant')
        plt.ylabel('Muon advantage: AdamW val loss - Muon val loss')
        plt.grid(True, alpha=0.25)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(outdir / 'advantage_vs_unique_tokens.png', dpi=180)
        plt.close()

    if 'n_params' in wide.columns and wide['n_params'].notna().any():
        plt.figure(figsize=(8, 5))
        for label, g in wide.groupby('dataset'):
            plt.scatter(g['n_params'], g['muon_advantage_loss'], label=label, s=60)
        plt.axhline(0, color='black', linewidth=1)
        plt.xscale('log')
        plt.xlabel('parameter count')
        plt.ylabel('Muon advantage: AdamW val loss - Muon val loss')
        plt.grid(True, alpha=0.25)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(outdir / 'advantage_vs_params.png', dpi=180)
        plt.close()

    report = []
    report.append('# Extended Chinchilla / Geometry Report')
    report.append('')
    report.append('Chinchilla-style accounting uses trained_tokens / n_params. Note that unique_tokens can be much smaller when the local corpus is resampled for more steps.')
    report.append('')
    report.append('## Aggregate')
    report.append('')
    report.append(agg.to_markdown(index=False, floatfmt='.4f'))
    report.append('')
    report.append('## Strongest Threshold Correlations')
    report.append('')
    report.append(corr.head(12).to_markdown(index=False, floatfmt='.4f') if len(corr) else 'No correlations.')
    report.append('')
    report.append('## Best Threshold Stumps')
    report.append('')
    report.append(th.head(12).to_markdown(index=False, floatfmt='.4f') if len(th) else 'No valid threshold splits.')
    report.append('')
    report.append('## Files')
    report.append('')
    report.append('- bpe_scaling_logs.csv')
    report.append('- advantage_table_extended.csv')
    report.append('- aggregate_extended.csv')
    report.append('- threshold_regression_table.csv')
    report.append('- threshold_search.csv')
    (outdir / 'REPORT.md').write_text('\n'.join(report))
    return wide, agg, corr, th


def run_data5(root, cli_args, device):
    outdir = root / 'results_data5_chinchilla_v1'
    tok, token_paths, token_meta = prepare_tokenizer_and_data(outdir, cli_args.vocab_size)
    vocab_size = tok.get_vocab_size()
    variant_paths, variant_meta = make_data_scale_variants(outdir, token_paths)
    cfg = SCALE_MODEL_CONFIGS['small1']
    steps, n_params, trained_tokens = chinchilla_steps(cfg, vocab_size, cli_args.block_size, cli_args.target_d_per_n)
    specs = []
    seeds = [int(s) for s in cli_args.seeds.split(',') if s]
    for name in DATA_SCALE_NAMES:
        specs.append({
            'dataset': name,
            'cfg': cfg,
            'steps': steps,
            'seeds': seeds,
            'extra': {
                'experiment': 'data5_chinchilla',
                'scale_axis': 'unique_data_tokens',
                'intervention': 'none',
                'source_dataset': 'mixed_large',
                'planned_n_params': n_params,
                'planned_trained_tokens': trained_tokens,
            },
        })
    meta = {**variant_meta}
    wide, agg, corr, th = run_specs(outdir, specs, variant_paths, vocab_size, cli_args, device, token_meta=meta)
    return outdir, agg


def run_model5(root, cli_args, device):
    outdir = root / 'results_model5_chinchilla_v1'
    tok, token_paths, token_meta = prepare_tokenizer_and_data(outdir, cli_args.vocab_size)
    vocab_size = tok.get_vocab_size()
    specs = []
    seeds = [int(s) for s in cli_args.seeds.split(',') if s]
    for name, cfg in SCALE_MODEL_CONFIGS.items():
        steps, n_params, trained_tokens = chinchilla_steps(cfg, vocab_size, cli_args.block_size, cli_args.target_d_per_n)
        specs.append({
            'dataset': 'mixed_large',
            'cfg': cfg,
            'steps': steps,
            'seeds': seeds,
            'extra': {
                'experiment': 'model5_chinchilla',
                'scale_axis': 'model_params',
                'intervention': 'none',
                'source_dataset': 'mixed_large',
                'planned_n_params': n_params,
                'planned_trained_tokens': trained_tokens,
            },
        })
    meta = {k: {'unique_tokens': v['tokens']} for k, v in token_meta.items()}
    wide, agg, corr, th = run_specs(outdir, specs, token_paths, vocab_size, cli_args, device, token_meta=meta)
    return outdir, agg


def run_intervention(root, cli_args, device):
    outdir = root / 'results_geometry_intervention_v1'
    tok, token_paths, token_meta = prepare_tokenizer_and_data(outdir, cli_args.vocab_size)
    vocab_size = tok.get_vocab_size()
    variant_paths, variant_meta = make_geometry_variants(outdir, token_paths, vocab_size, cli_args.block_size, seed=cli_args.intervention_seed)
    seeds = [int(s) for s in cli_args.seeds.split(',') if s]
    small_cfg = SCALE_MODEL_CONFIGS['small1']
    large_cfg = SCALE_MODEL_CONFIGS['medium2']
    small_steps, small_params, small_tokens = chinchilla_steps(small_cfg, vocab_size, cli_args.block_size, cli_args.target_d_per_n)
    large_steps, large_params, large_tokens = chinchilla_steps(large_cfg, vocab_size, cli_args.block_size, cli_args.target_d_per_n)
    specs = [
        {
            'dataset': 'wiki_small_original',
            'cfg': small_cfg,
            'steps': small_steps,
            'seeds': seeds,
            'extra': {'experiment': 'geometry_intervention', 'scale_axis': 'intervention', 'intervention': 'small_original', 'source_dataset': 'wiki_small', 'planned_n_params': small_params, 'planned_trained_tokens': small_tokens},
        },
        {
            'dataset': 'wiki_small_isotropic_balanced',
            'cfg': small_cfg,
            'steps': small_steps,
            'seeds': seeds,
            'extra': {'experiment': 'geometry_intervention', 'scale_axis': 'intervention', 'intervention': 'small_isotropic_balanced', 'source_dataset': 'wiki_small', 'planned_n_params': small_params, 'planned_trained_tokens': small_tokens},
        },
        {
            'dataset': 'mixed_large_original',
            'cfg': large_cfg,
            'steps': large_steps,
            'seeds': seeds,
            'extra': {'experiment': 'geometry_intervention', 'scale_axis': 'intervention', 'intervention': 'large_original', 'source_dataset': 'mixed_large', 'planned_n_params': large_params, 'planned_trained_tokens': large_tokens},
        },
        {
            'dataset': 'mixed_large_anisotropic_pc1',
            'cfg': large_cfg,
            'steps': large_steps,
            'seeds': seeds,
            'extra': {'experiment': 'geometry_intervention', 'scale_axis': 'intervention', 'intervention': 'large_anisotropic_pc1', 'source_dataset': 'mixed_large', 'planned_n_params': large_params, 'planned_trained_tokens': large_tokens},
        },
    ]
    wide, agg, corr, th = run_specs(outdir, specs, variant_paths, vocab_size, cli_args, device, token_meta=variant_meta)
    return outdir, agg


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='muon_spectral_probe')
    p.add_argument('--mode', default='all', choices=['all', 'data5', 'model5', 'intervention'])
    p.add_argument('--vocab-size', type=int, default=8192)
    p.add_argument('--seeds', default='1,2,3')
    p.add_argument('--target-d-per-n', type=float, default=20.0)
    p.add_argument('--block-size', type=int, default=128)
    p.add_argument('--adam-lr', type=float, default=3e-4)
    p.add_argument('--muon-lr', type=float, default=1e-2)
    p.add_argument('--fallback-adam-lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=0.1)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--log-every', type=int, default=250)
    p.add_argument('--eval-batches', type=int, default=5)
    p.add_argument('--data-metric-chunks', type=int, default=1024)
    p.add_argument('--intervention-seed', type=int, default=123)
    args = p.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(json.dumps({'device': str(device), 'mode': args.mode, 'target_d_per_n': args.target_d_per_n}), flush=True)

    outputs = []
    if args.mode in ['all', 'data5']:
        outputs.append(run_data5(root, args, device)[0])
    if args.mode in ['all', 'model5']:
        outputs.append(run_model5(root, args, device)[0])
    if args.mode in ['all', 'intervention']:
        outputs.append(run_intervention(root, args, device)[0])
    print('WROTE_OUTPUTS')
    for out in outputs:
        print(out.resolve())


if __name__ == '__main__':
    main()
