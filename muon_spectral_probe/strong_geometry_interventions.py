import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
import bpe_scaling_threshold as base
import chinchilla_geometry_experiments as exp


def make_unigram_variant(outdir, token_path, vocab_size, name, alpha, seed):
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f'{name}.npy'
    if out.exists():
        return out
    arr = np.load(token_path, mmap_mode='r')
    counts = np.bincount(np.asarray(arr, dtype=np.int64), minlength=vocab_size).astype(np.float64)
    counts[:4] = 0.0
    p = np.power(counts + 1e-9, alpha)
    p = p / p.sum()
    rng = np.random.default_rng(seed)
    sampled = rng.choice(np.arange(vocab_size), size=len(arr), replace=True, p=p)
    sampled = sampled.astype(np.uint16 if vocab_size <= 65535 else np.int32)
    np.save(out, sampled)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--case', choices=['small_iso', 'large_aniso'], required=True)
    p.add_argument('--root', default='muon_spectral_probe')
    p.add_argument('--vocab-size', type=int, default=8192)
    p.add_argument('--seeds', default='1,2,3')
    p.add_argument('--target-d-per-n', type=float, default=20.0)
    p.add_argument('--block-size', type=int, default=128)
    p.add_argument('--adam-lr', type=float, default=3e-4)
    p.add_argument('--muon-lr', type=float, default=1e-2)
    p.add_argument('--fallback-adam-lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=0.1)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--log-every', type=int, default=500)
    p.add_argument('--eval-batches', type=int, default=5)
    p.add_argument('--data-metric-chunks', type=int, default=1024)
    p.add_argument('--variant-seed', type=int, default=123)
    args = p.parse_args()

    root = Path(args.root)
    if args.case == 'small_iso':
        outdir = root / 'results_geometry_strong_small_iso_v1'
        source = 'wiki_small'
        dataset = 'wiki_small_flat_unigram_a025'
        alpha = 0.25
        cfg = exp.SCALE_MODEL_CONFIGS['small1']
        intervention = 'small_flat_unigram_alpha0.25'
    else:
        outdir = root / 'results_geometry_strong_large_aniso_v1'
        source = 'mixed_large'
        dataset = 'mixed_large_sharp_unigram_a2'
        alpha = 2.0
        cfg = exp.SCALE_MODEL_CONFIGS['medium2']
        intervention = 'large_sharp_unigram_alpha2.0'

    tokenizer, token_paths, token_meta = exp.prepare_tokenizer_and_data(outdir, args.vocab_size)
    vocab_size = tokenizer.get_vocab_size()
    variant_dir = outdir / 'strong_geometry_variants'
    variant_path = make_unigram_variant(variant_dir, token_paths[source], vocab_size, dataset, alpha, args.variant_seed)
    arr = np.load(variant_path, mmap_mode='r')
    steps, n_params, trained_tokens = exp.chinchilla_steps(cfg, vocab_size, args.block_size, args.target_d_per_n)
    seeds = [int(s) for s in args.seeds.split(',') if s]
    specs = [{
        'dataset': dataset,
        'cfg': cfg,
        'steps': steps,
        'seeds': seeds,
        'extra': {
            'experiment': 'strong_geometry_intervention',
            'scale_axis': 'intervention',
            'intervention': intervention,
            'source_dataset': source,
            'planned_n_params': n_params,
            'planned_trained_tokens': trained_tokens,
            'unigram_alpha': alpha,
        },
    }]
    meta = {dataset: {'unique_tokens': int(len(arr)), 'source': source, 'unigram_alpha': alpha}}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(json.dumps({'case': args.case, 'dataset': dataset, 'alpha': alpha, 'device': str(device), 'steps': steps, 'n_params': n_params}), flush=True)
    exp.run_specs(outdir, specs, {dataset: variant_path}, vocab_size, args, device, token_meta=meta)
    print('WROTE', outdir.resolve(), flush=True)


if __name__ == '__main__':
    main()
