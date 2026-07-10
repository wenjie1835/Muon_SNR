import argparse
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset


def clean_text(s):
    return ' '.join(str(s).split())


def stream_bytes(path, config, split, max_bytes, seed=123, shuffle_buffer=2000):
    ds = load_dataset(path, config, split=split, streaming=True) if config else load_dataset(path, split=split, streaming=True)
    if shuffle_buffer:
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    out = bytearray()
    docs = 0
    for ex in ds:
        txt = ex.get('text') or ex.get('contents') or ex.get('content') or ''
        if not isinstance(txt, str) or len(txt) < 100:
            continue
        b = (clean_text(txt) + '\n').encode('utf-8', errors='ignore')
        out.extend(b)
        docs += 1
        if len(out) >= max_bytes:
            return bytes(out[:max_bytes]), docs
    return bytes(out), docs


def prepare_data(outdir, small_bytes, large_bytes):
    data_dir = Path(outdir) / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        'wiki_small': data_dir / 'wiki_small.bin',
        'wiki_large': data_dir / 'wiki_large.bin',
        'mixed_large': data_dir / 'mixed_large.bin',
    }
    meta = {}
    if not specs['wiki_small'].exists():
        b, docs = stream_bytes('wikimedia/wikipedia', '20231101.en', 'train', small_bytes, seed=11)
        specs['wiki_small'].write_bytes(b)
        meta['wiki_small'] = {'bytes': len(b), 'docs': docs}
    if not specs['wiki_large'].exists():
        b, docs = stream_bytes('wikimedia/wikipedia', '20231101.en', 'train', large_bytes, seed=12)
        specs['wiki_large'].write_bytes(b)
        meta['wiki_large'] = {'bytes': len(b), 'docs': docs}
    if not specs['mixed_large'].exists():
        each = large_bytes // 3
        parts = []
        total_docs = {}
        for name, path, cfg, seed in [
            ('wikipedia', 'wikimedia/wikipedia', '20231101.en', 21),
            ('c4', 'allenai/c4', 'en', 22),
            ('pile_uncopyrighted', 'monology/pile-uncopyrighted', None, 23),
        ]:
            b, docs = stream_bytes(path, cfg, 'train', each, seed=seed)
            parts.append(b)
            total_docs[name] = docs
        # Interleave at 4KB granularity so the LM sees mixed sources through training.
        chunks = []
        gran = 4096
        for i in range(0, each, gran):
            for p in parts:
                chunks.append(p[i:i+gran])
        b = b''.join(chunks)[:large_bytes]
        specs['mixed_large'].write_bytes(b)
        meta['mixed_large'] = {'bytes': len(b), 'docs': total_docs}
    if meta:
        (data_dir / 'prepare_meta.json').write_text(json.dumps(meta, indent=2))
    return specs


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
    def __init__(self, vocab_size=256, block_size=128, n_layer=4, n_head=4, n_embd=256, dropout=0.0):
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
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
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
        self.last_updates = {}
        self.muon_lr = muon_lr
        self.momentum = momentum
        self.weight_decay = weight_decay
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


def tensor_from_file(path):
    arr = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8).astype(np.int64)
    return torch.from_numpy(arr)


def split_data(data, split=0.95):
    n = int(len(data) * split)
    return data[:n], data[n:]


def get_batch(data, block_size, batch_size, device, gen):
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,), generator=gen)
    x = torch.stack([data[i:i+block_size] for i in ix]).to(device)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]).to(device)
    return x.long(), y.long()


def spectrum_metrics(vals):
    vals = vals.detach().float().abs()
    vals = vals[vals > 1e-12]
    if vals.numel() == 0:
        return {'erank': 0.0, 'erank_norm': 0.0, 'svd_entropy': 0.0, 'top1_energy': 0.0, 'top10_energy': 0.0}
    p = vals / vals.sum()
    ent = -(p * torch.log(p + 1e-30)).sum()
    er = torch.exp(ent)
    return {
        'erank': float(er.cpu()),
        'erank_norm': float((er / vals.numel()).cpu()),
        'svd_entropy': float((ent / math.log(vals.numel())).cpu()) if vals.numel() > 1 else 0.0,
        'top1_energy': float((vals[0] / vals.sum()).cpu()),
        'top10_energy': float((vals[:min(10, vals.numel())].sum() / vals.sum()).cpu()),
    }


def matrix_spectrum(M):
    with torch.no_grad():
        s = torch.linalg.svdvals(M.detach().float())
    return spectrum_metrics(s)


def activation_spectrum(acts):
    X = acts.detach().float().reshape(-1, acts.shape[-1])
    X = X - X.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(X)
    return spectrum_metrics(s * s)


def mean_metric_dict(dicts):
    if not dicts:
        return {'erank': 0.0, 'erank_norm': 0.0, 'svd_entropy': 0.0, 'top1_energy': 0.0, 'top10_energy': 0.0}
    keys = dicts[0].keys()
    return {k: float(np.mean([d[k] for d in dicts])) for k in keys}


def named_matrix_params(model):
    return [(n, p) for n, p in model.named_parameters() if p.ndim == 2 and 'wte' not in n and 'wpe' not in n and 'lm_head' not in n]


def evaluate(model, val_data, args, device, gen, batches=5):
    model.eval()
    losses = []
    acts_metrics = []
    with torch.no_grad():
        for i in range(batches):
            xb, yb = get_batch(val_data, args.block_size, args.batch_size, device, gen)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                _, loss, acts = model(xb, yb, return_acts=True)
            losses.append(float(loss.detach().cpu()))
            if i == 0:
                acts_metrics.append(activation_spectrum(acts))
    model.train()
    return float(np.mean(losses)), mean_metric_dict(acts_metrics)


def run_train(dataset_name, data_path, opt_name, lr, seed, args, device):
    torch.manual_seed(seed)
    gen = torch.Generator(device='cpu')
    gen.manual_seed(seed)
    data = tensor_from_file(data_path)
    train_data, val_data = split_data(data)
    model = TinyGPT(block_size=args.block_size, n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout).to(device)

    if opt_name == 'adamw':
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    elif opt_name == 'muon':
        opt = MuonOptimizer(list(model.named_parameters()), muon_lr=lr, adam_lr=args.fallback_adam_lr, weight_decay=args.weight_decay)
    else:
        raise ValueError(opt_name)

    records = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        xb, yb = get_batch(train_data, args.block_size, args.batch_size, device, gen)
        log_now = step == 1 or step % args.log_every == 0 or step == args.steps
        before = None
        if log_now:
            before = {n: p.detach().clone() for n, p in named_matrix_params(model)}
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            _, loss = model(xb, yb)
        loss.backward()
        grad_metrics = mean_metric_dict([matrix_spectrum(p.grad) for _, p in named_matrix_params(model) if p.grad is not None]) if log_now else None
        opt.step()
        if log_now:
            val_loss, act_metrics = evaluate(model, val_data, args, device, gen, batches=args.eval_batches)
            weights = mean_metric_dict([matrix_spectrum(p) for _, p in named_matrix_params(model)])
            updates = []
            for n, p in named_matrix_params(model):
                if before and n in before:
                    updates.append(matrix_spectrum(p.detach() - before[n]))
            update_metrics = mean_metric_dict(updates)
            rec = {
                'dataset': dataset_name,
                'optimizer': opt_name,
                'lr': lr,
                'seed': seed,
                'step': step,
                'train_loss': float(loss.detach().cpu()),
                'val_loss': val_loss,
                'seconds': time.time() - t0,
            }
            rec.update({f'activation_{k}': v for k, v in act_metrics.items()})
            rec.update({f'weight_{k}': v for k, v in weights.items()})
            rec.update({f'grad_{k}': v for k, v in grad_metrics.items()})
            rec.update({f'update_{k}': v for k, v in update_metrics.items()})
            records.append(rec)
            print(json.dumps(rec), flush=True)
    return records


def plot_results(df, outdir):
    outdir = Path(outdir)
    for metric in ['val_loss', 'activation_erank_norm', 'weight_svd_entropy', 'grad_svd_entropy', 'update_svd_entropy', 'update_top10_energy']:
        plt.figure(figsize=(9, 5.5))
        for (dataset, opt, lr), g in df.groupby(['dataset', 'optimizer', 'lr']):
            g = g.sort_values('step')
            ls = '-' if opt == 'muon' else '--'
            plt.plot(g.step, g[metric], linestyle=ls, marker='o', markersize=2.5, label=f'{dataset} {opt} lr={lr}')
        if metric == 'val_loss':
            plt.yscale('log')
        plt.xlabel('step')
        plt.ylabel(metric)
        plt.title(metric)
        plt.grid(True, alpha=0.25)
        plt.legend(fontsize=7, ncol=2)
        plt.tight_layout()
        plt.savefig(outdir / f'{metric}.png', dpi=180)
        plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--outdir', default='muon_spectral_probe/results_tiny_lm')
    p.add_argument('--small-bytes', type=int, default=2_000_000)
    p.add_argument('--large-bytes', type=int, default=6_000_000)
    p.add_argument('--datasets', default='wiki_small,wiki_large,mixed_large')
    p.add_argument('--steps', type=int, default=250)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--block-size', type=int, default=128)
    p.add_argument('--n-layer', type=int, default=4)
    p.add_argument('--n-head', type=int, default=4)
    p.add_argument('--n-embd', type=int, default=256)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--weight-decay', type=float, default=0.1)
    p.add_argument('--fallback-adam-lr', type=float, default=3e-4)
    p.add_argument('--adam-lrs', default='0.0003,0.001')
    p.add_argument('--muon-lrs', default='0.003,0.01')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--log-every', type=int, default=25)
    p.add_argument('--eval-batches', type=int, default=5)
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    specs = prepare_data(outdir, args.small_bytes, args.large_bytes)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    all_records = []
    selected = [x for x in args.datasets.split(',') if x]
    for dataset_name in selected:
        for lr in [float(x) for x in args.adam_lrs.split(',') if x]:
            print(f'RUN dataset={dataset_name} opt=adamw lr={lr}', flush=True)
            all_records.extend(run_train(dataset_name, specs[dataset_name], 'adamw', lr, args.seed, args, device))
        for lr in [float(x) for x in args.muon_lrs.split(',') if x]:
            print(f'RUN dataset={dataset_name} opt=muon lr={lr}', flush=True)
            all_records.extend(run_train(dataset_name, specs[dataset_name], 'muon', lr, args.seed, args, device))
    df = pd.DataFrame(all_records)
    df.to_csv(outdir / 'lm_spectral_logs.csv', index=False)
    final = df.sort_values('step').groupby(['dataset', 'optimizer', 'lr'], as_index=False).tail(1)
    final.to_csv(outdir / 'lm_final_grid.csv', index=False)
    best = final.sort_values('val_loss').groupby(['dataset', 'optimizer'], as_index=False).first()
    best.to_csv(outdir / 'lm_best_by_dataset_optimizer.csv', index=False)
    pivot = best.pivot(index='dataset', columns='optimizer', values='val_loss').reset_index()
    if {'adamw', 'muon'}.issubset(pivot.columns):
        pivot['muon_advantage_loss'] = pivot['adamw'] - pivot['muon']
    pivot.to_csv(outdir / 'lm_advantage_by_dataset.csv', index=False)
    plot_results(df, outdir)
    (outdir / 'config.json').write_text(json.dumps(vars(args), indent=2))
    print('WROTE', outdir.resolve())
    print(best.to_string(index=False))
    print(pivot.to_string(index=False))


if __name__ == '__main__':
    main()
