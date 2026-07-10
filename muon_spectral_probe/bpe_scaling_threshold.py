import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from tokenizers import ByteLevelBPETokenizer


DATASET_NAMES = ['wiki_small', 'wiki_large', 'mixed_large']


@dataclass
class ModelConfig:
    name: str
    n_layer: int
    n_head: int
    n_embd: int
    batch_size: int


MODEL_CONFIGS = {
    'small': ModelConfig('small', n_layer=4, n_head=4, n_embd=256, batch_size=64),
    'medium': ModelConfig('medium', n_layer=6, n_head=6, n_embd=384, batch_size=32),
}


def ensure_text_files(outdir: Path):
    data_dir = outdir / 'data_bpe'
    data_dir.mkdir(parents=True, exist_ok=True)
    src_dir = Path('muon_spectral_probe/results_tiny_lm_v1/data')
    paths = {}
    for name in DATASET_NAMES:
        txt_path = data_dir / f'{name}.txt'
        if not txt_path.exists():
            bin_path = src_dir / f'{name}.bin'
            if not bin_path.exists():
                raise FileNotFoundError(f'Missing {bin_path}; run tiny_lm data prep first')
            raw = bin_path.read_bytes().decode('utf-8', errors='ignore')
            txt_path.write_text(raw)
        paths[name] = txt_path
    return paths


def train_or_load_tokenizer(outdir: Path, text_paths, vocab_size: int):
    tok_dir = outdir / f'tokenizer_bpe_{vocab_size}'
    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab_file = tok_dir / 'vocab.json'
    merges_file = tok_dir / 'merges.txt'
    if not vocab_file.exists() or not merges_file.exists():
        tok = ByteLevelBPETokenizer()
        tok.train(
            files=[str(p) for p in text_paths.values()],
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=['<pad>', '<unk>', '<bos>', '<eos>'],
        )
        tok.save_model(str(tok_dir))
    tok = ByteLevelBPETokenizer(str(vocab_file), str(merges_file))
    tok.add_special_tokens(['<pad>', '<unk>', '<bos>', '<eos>'])
    return tok, tok_dir


def encode_or_load(outdir: Path, tokenizer, text_paths):
    encoded_dir = outdir / 'encoded'
    encoded_dir.mkdir(exist_ok=True)
    paths = {}
    meta = {}
    for name, txt in text_paths.items():
        npy = encoded_dir / f'{name}.npy'
        if not npy.exists():
            text = txt.read_text(errors='ignore')
            ids = tokenizer.encode(text).ids
            arr = np.asarray(ids, dtype=np.uint16 if tokenizer.get_vocab_size() <= 65535 else np.int32)
            np.save(npy, arr)
        arr = np.load(npy, mmap_mode='r')
        paths[name] = npy
        meta[name] = {'tokens': int(arr.shape[0]), 'vocab_size': tokenizer.get_vocab_size()}
    (encoded_dir / 'meta.json').write_text(json.dumps(meta, indent=2))
    return paths, meta


def token_data_metrics(token_path, vocab_size, block_size, max_chunks=2048, device='cuda'):
    arr = np.load(token_path, mmap_mode='r')
    n = len(arr)
    if n < block_size + 2:
        raise ValueError('not enough tokens')
    rng = np.random.default_rng(123)
    starts = rng.integers(0, n - block_size - 1, size=min(max_chunks, max(1, n // block_size)))
    X = torch.zeros((len(starts), vocab_size), dtype=torch.float32, device=device)
    for row, s in enumerate(starts):
        ids = torch.from_numpy(np.asarray(arr[s:s+block_size], dtype=np.int64)).to(device)
        ids = ids[(ids >= 0) & (ids < vocab_size)]
        X[row].scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.float32))
    X = X / (X.norm(dim=1, keepdim=True) + 1e-8)
    X = X - X.mean(dim=0, keepdim=True)
    # Work in sample Gram space for speed: eigenvalues of X X^T match nonzero covariance eigenvalues.
    G = X @ X.T / max(1, X.shape[0] - 1)
    vals = torch.linalg.eigvalsh(G).flip(0).clamp_min(0)
    return spectrum_from_values(vals, prefix='data')


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.dropout = dropout

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd, bias=False),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd, bias=False),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_layer, n_head, n_embd, dropout=0.0):
        super().__init__()
        self.block_size = block_size
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, return_acts=False):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)[None, :, :]
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        acts = self.ln_f(x)
        logits = self.lm_head(acts)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        if return_acts:
            return logits, loss, acts
        return logits, loss


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    X = G.float()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class MuonOptimizer:
    def __init__(self, named_params, muon_lr, adam_lr, weight_decay=0.1, momentum=0.95):
        self.muon = []
        self.other = []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            if p.ndim == 2 and 'wte' not in name and 'wpe' not in name and 'lm_head' not in name:
                self.muon.append((name, p))
            else:
                self.other.append(p)
        self.state = {id(p): torch.zeros_like(p) for _, p in self.muon}
        self.muon_lr = muon_lr
        self.adam_lr = adam_lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.last_updates = {}
        self.adam = torch.optim.AdamW(self.other, lr=adam_lr, betas=(0.9, 0.95), weight_decay=weight_decay) if self.other else None

    def zero_grad(self, set_to_none=True):
        for _, p in self.muon:
            p.grad = None if set_to_none else torch.zeros_like(p)
        if self.adam:
            self.adam.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self):
        self.last_updates = {}
        for name, p in self.muon:
            if p.grad is None:
                continue
            if self.weight_decay:
                p.mul_(1 - self.muon_lr * self.weight_decay)
            buf = self.state[id(p)]
            buf.mul_(self.momentum).add_(p.grad)
            u = zeropower_via_newtonschulz5(buf, steps=5)
            scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
            delta = -self.muon_lr * scale * u
            p.add_(delta)
            self.last_updates[name] = delta.detach().clone()
        if self.adam:
            self.adam.step()


def split_data(arr, split=0.95):
    n = int(len(arr) * split)
    return arr[:n], arr[n:]


def get_batch(data, block_size, batch_size, device, gen):
    n = len(data)
    ix = torch.randint(0, n - block_size - 1, (batch_size,), generator=gen)
    xs = [torch.from_numpy(np.asarray(data[int(i):int(i)+block_size], dtype=np.int64)) for i in ix]
    ys = [torch.from_numpy(np.asarray(data[int(i)+1:int(i)+block_size+1], dtype=np.int64)) for i in ix]
    return torch.stack(xs).to(device), torch.stack(ys).to(device)


def spectrum_from_values(vals, prefix=''):
    vals = vals.detach().float().abs()
    vals = vals[vals > 1e-12]
    if vals.numel() == 0:
        base = {'erank': 0.0, 'erank_norm': 0.0, 'svd_entropy': 0.0, 'top1_energy': 0.0, 'top10_energy': 0.0, 'slope': 0.0}
    else:
        vals = vals.sort(descending=True).values
        p = vals / vals.sum()
        ent = -(p * torch.log(p + 1e-30)).sum()
        er = torch.exp(ent)
        ranks = torch.arange(1, vals.numel() + 1, device=vals.device, dtype=torch.float32)
        k = min(vals.numel(), 64)
        if k >= 3:
            x = torch.log(ranks[:k])
            y = torch.log(vals[:k] / vals[0] + 1e-30)
            xm = x.mean(); ym = y.mean()
            slope = (((x - xm) * (y - ym)).sum() / (((x - xm) ** 2).sum() + 1e-12)).item()
        else:
            slope = 0.0
        base = {
            'erank': float(er.cpu()),
            'erank_norm': float((er / vals.numel()).cpu()),
            'svd_entropy': float((ent / math.log(vals.numel())).cpu()) if vals.numel() > 1 else 0.0,
            'top1_energy': float((vals[0] / vals.sum()).cpu()),
            'top10_energy': float((vals[:min(10, vals.numel())].sum() / vals.sum()).cpu()),
            'slope': float(slope),
        }
    return {f'{prefix}_{k}' if prefix else k: v for k, v in base.items()}


def matrix_spectrum(M, prefix=''):
    with torch.no_grad():
        s = torch.linalg.svdvals(M.detach().float())
    return spectrum_from_values(s, prefix=prefix)


def activation_spectrum(acts, prefix='activation'):
    X = acts.detach().float().reshape(-1, acts.shape[-1])
    X = X - X.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(X)
    return spectrum_from_values(s * s, prefix=prefix)


def mean_dict(dicts):
    if not dicts:
        return {}
    keys = sorted(dicts[0].keys())
    return {k: float(np.mean([d[k] for d in dicts])) for k in keys}


def named_matrix_params(model):
    return [(n, p) for n, p in model.named_parameters() if p.ndim == 2 and 'wte' not in n and 'wpe' not in n and 'lm_head' not in n]


def evaluate(model, val_data, args, cfg, device, gen, batches):
    model.eval()
    losses = []
    act = None
    with torch.no_grad():
        for i in range(batches):
            xb, yb = get_batch(val_data, args.block_size, cfg.batch_size, device, gen)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                _, loss, acts = model(xb, yb, return_acts=True)
            losses.append(float(loss.detach().cpu()))
            if i == 0:
                act = activation_spectrum(acts)
    model.train()
    out = {'val_loss': float(np.mean(losses))}
    out.update(act or {})
    return out


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def run_one(dataset, token_path, data_metrics, cfg, opt_name, seed, args, device, vocab_size):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device='cpu'); gen.manual_seed(seed)
    arr = np.load(token_path, mmap_mode='r')
    train_data, val_data = split_data(arr)
    model = TinyGPT(vocab_size=vocab_size, block_size=args.block_size, n_layer=cfg.n_layer, n_head=cfg.n_head, n_embd=cfg.n_embd, dropout=args.dropout).to(device)
    n_params = count_params(model)
    if opt_name == 'adamw':
        lr = args.adam_lr
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    else:
        lr = args.muon_lr
        opt = MuonOptimizer(list(model.named_parameters()), muon_lr=lr, adam_lr=args.fallback_adam_lr, weight_decay=args.weight_decay)

    rows = []
    t0 = time.time()

    def log_row(step, train_loss=None, grad_metrics=None, update_metrics=None):
        ev = evaluate(model, val_data, args, cfg, device, gen, args.eval_batches)
        weight_metrics = mean_dict([matrix_spectrum(p, prefix='weight') for _, p in named_matrix_params(model)])
        row = {
            'dataset': dataset,
            'model_size': cfg.name,
            'n_layer': cfg.n_layer,
            'n_head': cfg.n_head,
            'n_embd': cfg.n_embd,
            'batch_size': cfg.batch_size,
            'n_params': n_params,
            'optimizer': opt_name,
            'lr': lr,
            'seed': seed,
            'step': step,
            'train_loss': float(train_loss) if train_loss is not None else np.nan,
            'seconds': time.time() - t0,
            **data_metrics,
            **ev,
            **weight_metrics,
        }
        if grad_metrics:
            row.update(grad_metrics)
        if update_metrics:
            row.update(update_metrics)
        rows.append(row)
        print(json.dumps({k: row[k] for k in ['dataset','model_size','optimizer','seed','step','val_loss','activation_erank_norm','activation_slope'] if k in row}), flush=True)

    log_row(0)
    for step in range(1, args.steps + 1):
        xb, yb = get_batch(train_data, args.block_size, cfg.batch_size, device, gen)
        log_now = step % args.log_every == 0 or step == args.steps
        before = None
        if log_now:
            before = {n: p.detach().clone() for n, p in named_matrix_params(model)}
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            _, loss = model(xb, yb)
        loss.backward()
        grad_metrics = None
        if log_now:
            grad_metrics = mean_dict([matrix_spectrum(p.grad, prefix='grad') for _, p in named_matrix_params(model) if p.grad is not None])
        opt.step()
        if log_now:
            updates = []
            for n, p in named_matrix_params(model):
                if before and n in before:
                    updates.append(matrix_spectrum(p.detach() - before[n], prefix='update'))
            update_metrics = mean_dict(updates)
            log_row(step, train_loss=float(loss.detach().cpu()), grad_metrics=grad_metrics, update_metrics=update_metrics)
    return rows


def threshold_search(df, predictors, target):
    rows = []
    for pred in predictors:
        x = df[pred].dropna().values
        if len(np.unique(x)) < 3:
            continue
        candidates = np.quantile(x, np.linspace(0.15, 0.85, 15))
        for thr in sorted(set(float(c) for c in candidates)):
            left = df[df[pred] <= thr][target]
            right = df[df[pred] > thr][target]
            if len(left) < 3 or len(right) < 3:
                continue
            pred_vals = np.where(df[pred].values <= thr, left.mean(), right.mean())
            y = df[target].values
            sse = float(((y - pred_vals) ** 2).sum())
            sst = float(((y - y.mean()) ** 2).sum()) + 1e-12
            rows.append({
                'predictor': pred,
                'threshold': thr,
                'left_n': len(left),
                'right_n': len(right),
                'left_mean_advantage': float(left.mean()),
                'right_mean_advantage': float(right.mean()),
                'effect_right_minus_left': float(right.mean() - left.mean()),
                'r2_stump': 1 - sse / sst,
            })
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values('r2_stump', ascending=False)
    return out


def summarize(outdir: Path):
    logs = pd.read_csv(outdir / 'bpe_scaling_logs.csv')
    final = logs.sort_values('step').groupby(['dataset','model_size','optimizer','seed'], as_index=False).tail(1)
    final.to_csv(outdir / 'final_rows.csv', index=False)
    wide = final.pivot_table(index=['dataset','model_size','seed'], columns='optimizer', values='val_loss').reset_index()
    wide['muon_advantage_loss'] = wide['adamw'] - wide['muon']
    wide['muon_advantage_pct'] = (wide['adamw'] / wide['muon'] - 1) * 100
    # Add predictor geometry from step 0 and final AdamW baseline.
    step0 = logs[logs.step == 0].sort_values('optimizer').groupby(['dataset','model_size','seed'], as_index=False).first()
    step0_cols = ['dataset','model_size','seed','data_erank_norm','data_svd_entropy','data_slope','activation_erank_norm','activation_svd_entropy','activation_slope','activation_top10_energy','n_params']
    step0 = step0[step0_cols].rename(columns={c: f'init_{c}' for c in step0_cols if c not in ['dataset','model_size','seed']})
    adam_final = final[final.optimizer == 'adamw'][['dataset','model_size','seed','activation_erank_norm','activation_svd_entropy','activation_slope','activation_top10_energy','grad_svd_entropy','weight_svd_entropy']]
    adam_final = adam_final.rename(columns={c: f'adam_final_{c}' for c in adam_final.columns if c not in ['dataset','model_size','seed']})
    reg = wide.merge(step0, on=['dataset','model_size','seed']).merge(adam_final, on=['dataset','model_size','seed'])
    reg.to_csv(outdir / 'threshold_regression_table.csv', index=False)

    predictors = [c for c in reg.columns if c.startswith('init_') or c.startswith('adam_final_')]
    corr_rows = []
    for p in predictors:
        if reg[p].nunique() > 1:
            rho, pv = spearmanr(reg[p], reg['muon_advantage_loss'])
            corr_rows.append({'predictor': p, 'spearman_rho': float(rho), 'p_value': float(pv) if not np.isnan(pv) else np.nan})
    corr = pd.DataFrame(corr_rows, columns=['predictor','spearman_rho','p_value'])
    if len(corr):
        corr = corr.sort_values('spearman_rho', ascending=False)
    corr.to_csv(outdir / 'threshold_spearman.csv', index=False)
    th = threshold_search(reg, predictors, 'muon_advantage_loss')
    th.to_csv(outdir / 'threshold_search.csv', index=False)

    # Linear regression, small-N diagnostic only.
    useful = [p for p in predictors if reg[p].nunique() > 1]
    X = reg[useful].fillna(reg[useful].median()).values
    y = reg['muon_advantage_loss'].values
    lr_rows = []
    if len(useful) and len(reg) >= 6:
        # Univariate coefficients are more stable at this small N.
        for p in useful:
            Xp = reg[[p]].fillna(reg[p].median()).values
            model = LinearRegression().fit(Xp, y)
            lr_rows.append({'predictor': p, 'coef': float(model.coef_[0]), 'intercept': float(model.intercept_), 'r2': float(model.score(Xp, y))})
    lin = pd.DataFrame(lr_rows, columns=['predictor','coef','intercept','r2'])
    if len(lin):
        lin = lin.sort_values('r2', ascending=False)
    lin.to_csv(outdir / 'threshold_univariate_linear.csv', index=False)

    # Plots.
    for metric in ['val_loss','activation_erank_norm','activation_slope','activation_top10_energy','update_svd_entropy','update_top10_energy','grad_svd_entropy']:
        plt.figure(figsize=(10,6))
        for (dataset, size, opt), g in logs.groupby(['dataset','model_size','optimizer']):
            curve = g.groupby('step')[metric].mean().reset_index()
            ls = '-' if opt == 'muon' else '--'
            plt.plot(curve.step, curve[metric], linestyle=ls, marker='o', markersize=2.5, label=f'{dataset} {size} {opt}')
        if metric == 'val_loss':
            plt.yscale('log')
        plt.xlabel('step')
        plt.ylabel(metric)
        plt.grid(True, alpha=0.25)
        plt.legend(fontsize=7, ncol=2)
        plt.tight_layout()
        plt.savefig(outdir / f'{metric}_curves.png', dpi=180)
        plt.close()

    plt.figure(figsize=(8,5))
    for size, g in reg.groupby('model_size'):
        plt.scatter(g['adam_final_activation_erank_norm'], g['muon_advantage_loss'], label=size, s=70)
        for _, r in g.iterrows():
            plt.text(r['adam_final_activation_erank_norm'], r['muon_advantage_loss'], f"{r['dataset']}-s{int(r['seed'])}", fontsize=7)
    plt.axhline(0, color='black', linewidth=1)
    plt.xlabel('AdamW final activation normalized eRank')
    plt.ylabel('Muon advantage: AdamW val loss - Muon val loss')
    plt.title('Threshold-regression diagnostic')
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / 'advantage_vs_activation_erank.png', dpi=180)
    plt.close()

    report = []
    report.append('# BPE Scaling Threshold Report')
    report.append('')
    report.append('This run uses a trained ByteLevel BPE tokenizer, 3 seeds, longer training than the byte-level probe, and two model scales.')
    report.append('')
    report.append('## Final Advantage')
    report.append('')
    agg = reg.groupby(['dataset','model_size']).agg(
        adamw_val_loss=('adamw','mean'),
        muon_val_loss=('muon','mean'),
        muon_advantage_loss=('muon_advantage_loss','mean'),
        muon_advantage_pct=('muon_advantage_pct','mean'),
    ).reset_index()
    report.append(agg.to_markdown(index=False, floatfmt='.4f'))
    report.append('')
    report.append('## Strongest Spearman Correlations With Muon Advantage')
    report.append('')
    report.append(corr.head(10).to_markdown(index=False, floatfmt='.4f'))
    report.append('')
    report.append('## Best Threshold Stumps')
    report.append('')
    report.append(th.head(10).to_markdown(index=False, floatfmt='.4f') if len(th) else 'No valid threshold splits.')
    report.append('')
    report.append('## Caveat')
    report.append('')
    report.append('This is still a mechanism-scale experiment. The threshold regression has small N and should be interpreted as a screening result, not a final statistical claim.')
    (outdir / 'REPORT.md').write_text('\n'.join(report))
    return reg, corr, th


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--outdir', default='muon_spectral_probe/results_bpe_scaling')
    p.add_argument('--vocab-size', type=int, default=8192)
    p.add_argument('--datasets', default='wiki_small,wiki_large,mixed_large')
    p.add_argument('--model-sizes', default='small,medium')
    p.add_argument('--seeds', default='1,2,3')
    p.add_argument('--steps', type=int, default=800)
    p.add_argument('--block-size', type=int, default=128)
    p.add_argument('--adam-lr', type=float, default=3e-4)
    p.add_argument('--muon-lr', type=float, default=1e-2)
    p.add_argument('--fallback-adam-lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=0.1)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--eval-batches', type=int, default=5)
    p.add_argument('--data-metric-chunks', type=int, default=1024)
    p.add_argument('--summarize-only', action='store_true')
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        summarize(outdir)
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    text_paths = ensure_text_files(outdir)
    tok, tok_dir = train_or_load_tokenizer(outdir, text_paths, args.vocab_size)
    token_paths, token_meta = encode_or_load(outdir, tok, text_paths)
    vocab_size = tok.get_vocab_size()

    datasets = [d for d in args.datasets.split(',') if d]
    sizes = [s for s in args.model_sizes.split(',') if s]
    seeds = [int(s) for s in args.seeds.split(',') if s]

    data_metrics = {}
    for d in datasets:
        print(f'Computing data metrics for {d}', flush=True)
        data_metrics[d] = token_data_metrics(token_paths[d], vocab_size, args.block_size, max_chunks=args.data_metric_chunks, device=device.type)

    rows = []
    for size in sizes:
        cfg = MODEL_CONFIGS[size]
        for dataset in datasets:
            for seed in seeds:
                for opt_name in ['adamw', 'muon']:
                    print(f'RUN dataset={dataset} size={size} opt={opt_name} seed={seed}', flush=True)
                    rows.extend(run_one(dataset, token_paths[dataset], data_metrics[dataset], cfg, opt_name, seed, args, device, vocab_size))
                    pd.DataFrame(rows).to_csv(outdir / 'bpe_scaling_logs.csv', index=False)

    (outdir / 'config.json').write_text(json.dumps(vars(args), indent=2))
    (outdir / 'token_meta.json').write_text(json.dumps(token_meta, indent=2))
    reg, corr, th = summarize(outdir)
    print('WROTE', outdir.resolve(), flush=True)
    print(reg.groupby(['dataset','model_size'])[['adamw','muon','muon_advantage_loss','muon_advantage_pct']].mean().to_string(), flush=True)
    print(corr.head(8).to_string(index=False), flush=True)
    print(th.head(8).to_string(index=False) if len(th) else 'no thresholds', flush=True)


if __name__ == '__main__':
    main()
