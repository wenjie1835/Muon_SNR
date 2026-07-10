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
import torch.nn.functional as F


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    # Newton-Schulz quintic iteration used by Muon-style optimizers.
    # Produces an approximate polar factor with flattened singular values.
    X = G.float()
    if X.ndim != 2:
        raise ValueError('Muon update expects a 2D matrix')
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


class MuonMatrix:
    def __init__(self, param, lr=0.03, momentum=0.95, weight_decay=0.0, ns_steps=5):
        self.param = param
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.ns_steps = ns_steps
        self.buf = torch.zeros_like(param)
        self.last_update = None

    @torch.no_grad()
    def step(self):
        if self.param.grad is None:
            return
        if self.weight_decay:
            self.param.mul_(1 - self.lr * self.weight_decay)
        self.buf.mul_(self.momentum).add_(self.param.grad)
        u = zeropower_via_newtonschulz5(self.buf, steps=self.ns_steps)
        # Common Muon scale keeps update magnitude comparable across aspect ratios.
        scale = math.sqrt(max(1.0, self.param.shape[0] / self.param.shape[1]))
        self.param.add_(u, alpha=-self.lr * scale)
        self.last_update = u.detach().clone()


def spectrum_metrics_from_eigs(vals):
    vals = torch.as_tensor(vals, dtype=torch.float64)
    vals = vals[vals > 0]
    p = vals / vals.sum()
    entropy = -(p * torch.log(p + 1e-300)).sum()
    erank = torch.exp(entropy).item()
    return {
        'erank': erank,
        'erank_norm': erank / len(vals),
        'spectral_entropy': (entropy / math.log(len(vals))).item() if len(vals) > 1 else 0.0,
        'top1_ratio': (vals[0] / vals.sum()).item(),
        'top10_ratio': (vals[:min(10, len(vals))].sum() / vals.sum()).item(),
    }


def singular_metrics(M):
    with torch.no_grad():
        s = torch.linalg.svdvals(M.float()).double()
    return spectrum_metrics_from_eigs(s)


def make_lambdas(dim, alpha, device):
    ranks = torch.arange(1, dim + 1, device=device, dtype=torch.float64)
    lam = ranks.pow(-alpha)
    lam = lam / lam.mean()
    return lam.float()


def sample_batch(batch, lambdas, W_true, noise_std, generator):
    z = torch.randn(batch, lambdas.numel(), device=lambdas.device, generator=generator)
    x = z * torch.sqrt(lambdas)
    y = x @ W_true.T
    if noise_std > 0:
        y = y + noise_std * torch.randn(y.shape, device=y.device, generator=generator)
    return x, y


def run_one(alpha, opt_name, lr, seed, args, device):
    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 1009)
    din = args.dim
    dout = args.dim
    lambdas = make_lambdas(din, alpha, device)
    W_true = torch.randn(dout, din, device=device, generator=gen) / math.sqrt(din)
    W = torch.zeros(dout, din, device=device, requires_grad=True)

    if opt_name == 'adamw':
        opt = torch.optim.AdamW([W], lr=lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
        muon = None
    elif opt_name == 'muon':
        opt = None
        muon = MuonMatrix(W, lr=lr, momentum=0.95, weight_decay=args.weight_decay, ns_steps=5)
    else:
        raise ValueError(opt_name)

    val_x, val_y = sample_batch(args.val_batch, lambdas, W_true, args.noise_std, gen)
    records = []
    final_loss = None
    threshold = None
    t0 = time.time()
    for step in range(1, args.steps + 1):
        x, y = sample_batch(args.batch, lambdas, W_true, args.noise_std, gen)
        pred = x @ W.T
        loss = F.mse_loss(pred, y)
        if opt is not None:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = W.grad.detach().clone()
            opt.step()
            update = -lr * grad
        else:
            if W.grad is not None:
                W.grad = None
            loss.backward()
            grad = W.grad.detach().clone()
            muon.step()
            update = muon.last_update

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            with torch.no_grad():
                val_loss = F.mse_loss(val_x @ W.T, val_y).item()
                final_loss = val_loss
                if threshold is None and val_loss <= args.loss_threshold:
                    threshold = step
                rec = {
                    'alpha': alpha,
                    'optimizer': opt_name,
                    'lr': lr,
                    'seed': seed,
                    'step': step,
                    'train_loss': loss.item(),
                    'val_loss': val_loss,
                    'seconds': time.time() - t0,
                }
                rec.update({f'input_{k}': v for k, v in spectrum_metrics_from_eigs(lambdas.double()).items()})
                rec.update({f'weight_{k}': v for k, v in singular_metrics(W).items()})
                rec.update({f'grad_{k}': v for k, v in singular_metrics(grad).items()})
                rec.update({f'update_{k}': v for k, v in singular_metrics(update).items()})
                records.append(rec)
    return records, final_loss, threshold


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--outdir', default='muon_spectral_probe/results_synthetic')
    p.add_argument('--alphas', default='0.0,0.5,1.0,1.5,2.0')
    p.add_argument('--dim', type=int, default=256)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--val-batch', type=int, default=8192)
    p.add_argument('--seeds', default='1,2,3')
    p.add_argument('--adam-lrs', default='0.001,0.003,0.01')
    p.add_argument('--muon-lrs', default='0.005,0.01,0.02,0.04')
    p.add_argument('--noise-std', type=float, default=0.01)
    p.add_argument('--weight-decay', type=float, default=0.0)
    p.add_argument('--log-every', type=int, default=25)
    p.add_argument('--loss-threshold', type=float, default=0.02)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    alphas = [float(x) for x in args.alphas.split(',') if x]
    seeds = [int(x) for x in args.seeds.split(',') if x]
    adam_lrs = [float(x) for x in args.adam_lrs.split(',') if x]
    muon_lrs = [float(x) for x in args.muon_lrs.split(',') if x]

    all_records = []
    final_rows = []
    for alpha in alphas:
        for opt_name, lrs in [('adamw', adam_lrs), ('muon', muon_lrs)]:
            for lr in lrs:
                for seed in seeds:
                    print(f'RUN alpha={alpha} opt={opt_name} lr={lr} seed={seed}', flush=True)
                    recs, final_loss, threshold = run_one(alpha, opt_name, lr, seed, args, device)
                    all_records.extend(recs)
                    final_rows.append({
                        'alpha': alpha,
                        'optimizer': opt_name,
                        'lr': lr,
                        'seed': seed,
                        'final_val_loss': final_loss,
                        'steps_to_threshold': threshold if threshold is not None else args.steps + 1,
                    })

    logs = pd.DataFrame(all_records)
    finals = pd.DataFrame(final_rows)
    logs.to_csv(outdir / 'spectral_logs.csv', index=False)
    finals.to_csv(outdir / 'final_grid.csv', index=False)

    best = finals.sort_values('final_val_loss').groupby(['alpha', 'optimizer'], as_index=False).first()
    best.to_csv(outdir / 'best_by_alpha_optimizer.csv', index=False)
    pivot = best.pivot(index='alpha', columns='optimizer', values='final_val_loss').reset_index()
    if {'adamw', 'muon'}.issubset(pivot.columns):
        pivot['muon_advantage_loss'] = pivot['adamw'] - pivot['muon']
        pivot['muon_relative_advantage_pct'] = (pivot['adamw'] / pivot['muon'] - 1.0) * 100.0
    pivot.to_csv(outdir / 'advantage_by_alpha.csv', index=False)

    plt.figure(figsize=(8, 5))
    for opt_name in ['adamw', 'muon']:
        sub = best[best.optimizer == opt_name].sort_values('alpha')
        plt.plot(sub.alpha, sub.final_val_loss, marker='o', label=opt_name)
    plt.yscale('log')
    plt.xlabel('Input covariance spectral decay alpha')
    plt.ylabel('Best final validation MSE')
    plt.title('Best Tuned AdamW vs Muon Across Input Spectrum')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / 'best_loss_by_alpha.png', dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    if 'muon_advantage_loss' in pivot.columns:
        plt.axhline(0, color='black', linewidth=1)
        plt.plot(pivot.alpha, pivot.muon_advantage_loss, marker='o')
    plt.xlabel('Input covariance spectral decay alpha')
    plt.ylabel('AdamW best loss - Muon best loss')
    plt.title('Positive Means Muon Wins')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / 'muon_advantage_by_alpha.png', dpi=180)
    plt.close()

    # Update/weight entropy curves for best LR per alpha/optimizer.
    merged = logs.merge(best[['alpha', 'optimizer', 'lr']], on=['alpha', 'optimizer', 'lr'])
    for metric in ['update_spectral_entropy', 'weight_spectral_entropy', 'grad_spectral_entropy']:
        plt.figure(figsize=(9, 5.5))
        for (alpha, opt_name), g in merged.groupby(['alpha', 'optimizer']):
            curve = g.groupby('step')[metric].mean().reset_index()
            linestyle = '-' if opt_name == 'muon' else '--'
            plt.plot(curve.step, curve[metric], linestyle=linestyle, label=f'{opt_name} alpha={alpha}')
        plt.xlabel('step')
        plt.ylabel(metric)
        plt.title(metric.replace('_', ' '))
        plt.grid(True, alpha=0.25)
        plt.legend(fontsize=7, ncol=2)
        plt.tight_layout()
        plt.savefig(outdir / f'{metric}.png', dpi=180)
        plt.close()

    with open(outdir / 'config.json', 'w') as f:
        json.dump(vars(args), f, indent=2)
    print('WROTE', outdir.resolve())
    print(best.to_string(index=False))
    print(pivot.to_string(index=False))


if __name__ == '__main__':
    main()
