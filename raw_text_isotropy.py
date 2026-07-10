#!/usr/bin/env python
import argparse
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_dataset
from scipy.sparse.linalg import LinearOperator, svds
from sklearn.feature_extraction.text import HashingVectorizer

WORD_RE = re.compile(r"\S+")

@dataclass
class DatasetSpec:
    name: str
    path: str
    config: str | None
    split: str
    field: str = 'text'

DATASETS = [
    DatasetSpec('wikipedia', 'wikimedia/wikipedia', '20231101.en', 'train'),
    DatasetSpec('c4', 'allenai/c4', 'en', 'train'),
    DatasetSpec('pile_uncopyrighted', 'monology/pile-uncopyrighted', None, 'train'),
]

FALLBACKS = {
    'pile_uncopyrighted': [DatasetSpec('pile_10k_fallback', 'NeelNanda/pile-10k', None, 'train')],
}

def load_stream(spec: DatasetSpec, seed: int, shuffle_buffer: int):
    kwargs = dict(split=spec.split, streaming=True)
    ds = load_dataset(spec.path, spec.config, **kwargs) if spec.config else load_dataset(spec.path, **kwargs)
    if shuffle_buffer > 0:
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    return ds

def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def chunks_from_text(text: str, chunk_words: int, min_words: int, max_chunks_per_doc: int):
    words = WORD_RE.findall(clean_text(text))
    if len(words) < min_words:
        return
    if len(words) <= chunk_words:
        yield " ".join(words)
        return
    made = 0
    stride = chunk_words
    for start in range(0, len(words) - min_words + 1, stride):
        piece = words[start:start + chunk_words]
        if len(piece) >= min_words:
            yield " ".join(piece)
            made += 1
            if made >= max_chunks_per_doc:
                return

def collect_chunks(spec: DatasetSpec, target: int, args):
    errors = []
    specs_to_try = [spec] + FALLBACKS.get(spec.name, [])
    for active in specs_to_try:
        chunks = []
        docs_seen = 0
        t0 = time.time()
        try:
            ds = load_stream(active, args.seed, args.shuffle_buffer)
            for ex in ds:
                docs_seen += 1
                text = ex.get(active.field) or ex.get('text') or ex.get('contents') or ex.get('content') or ''
                if not isinstance(text, str) or not text.strip():
                    continue
                for ch in chunks_from_text(text, args.chunk_words, args.min_words, args.max_chunks_per_doc):
                    chunks.append(ch)
                    if len(chunks) >= target:
                        meta = {
                            'requested_name': spec.name,
                            'used_name': active.name,
                            'path': active.path,
                            'config': active.config,
                            'split': active.split,
                            'chunks': len(chunks),
                            'docs_seen': docs_seen,
                            'seconds': time.time() - t0,
                        }
                        return chunks, meta
            raise RuntimeError(f'only collected {len(chunks)} chunks from {docs_seen} docs')
        except Exception as e:
            errors.append({'candidate': active.__dict__, 'error': repr(e)})
            print(f'[WARN] {active.name} failed: {e}', flush=True)
    raise RuntimeError(json.dumps(errors, ensure_ascii=False, indent=2))

def centered_top_spectrum(X, k: int):
    n, d = X.shape
    if n < 4:
        raise ValueError('need at least 4 samples')
    k_eff = min(k, n - 2, d - 2)
    X = X.tocsr()
    mean = np.asarray(X.mean(axis=0)).ravel()
    ones = np.ones(n, dtype=np.float64)

    def matvec(v):
        return X @ v - float(mean @ v) * ones

    def rmatvec(u):
        return X.T @ u - mean * float(np.sum(u))

    op = LinearOperator((n, d), matvec=matvec, rmatvec=rmatvec, dtype=np.float64)
    s = svds(op, k=k_eff, which='LM', return_singular_vectors=False, tol=1e-4, maxiter=1000)
    s = np.sort(s)[::-1]
    eig = (s ** 2) / (n - 1)
    total_var = (float(X.multiply(X).sum()) - n * float(mean @ mean)) / (n - 1)
    total_var = max(total_var, np.finfo(float).eps)
    return eig, total_var

def spectrum_metrics(eig, total_var):
    ratios = eig / total_var
    top1 = float(ratios[0])
    top10 = float(ratios[:min(10, len(ratios))].sum())
    top50 = float(ratios[:min(50, len(ratios))].sum())
    topk = float(ratios.sum())
    ranks = np.arange(1, len(eig) + 1, dtype=np.float64)
    valid = eig > 0
    slope = float(np.polyfit(np.log(ranks[valid]), np.log(eig[valid]), 1)[0]) if valid.sum() >= 3 else float('nan')
    p_top = ratios[ratios > 0]
    tail = max(0.0, 1.0 - float(ratios.sum()))
    buckets = np.concatenate([p_top, np.array([tail])]) if tail > 0 else p_top
    spectral_entropy_lower = float(-np.sum(buckets * np.log(buckets + 1e-300)) / math.log(len(buckets))) if len(buckets) > 1 else 0.0
    return {
        'top1_ratio': top1,
        'top10_ratio': top10,
        'top50_ratio': top50,
        'topk_ratio': topk,
        'power_law_slope_topk': slope,
        'spectral_entropy_lower': spectral_entropy_lower,
    }

def plot_results(df: pd.DataFrame, outdir: Path):
    metrics = ['top1_ratio', 'top10_ratio', 'top50_ratio', 'power_law_slope_topk', 'spectral_entropy_lower']
    labels = {
        'top1_ratio': 'Top-1 variance ratio',
        'top10_ratio': 'Top-10 variance ratio',
        'top50_ratio': 'Top-50 variance ratio',
        'power_law_slope_topk': 'Log-log spectral slope (top k)',
        'spectral_entropy_lower': 'Spectral entropy lower bound',
    }
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    axes = axes.ravel()
    for ax, metric in zip(axes, metrics):
        for name, g in df.groupby('dataset'):
            g = g.sort_values('sample_size')
            ax.plot(g['sample_size'], g[metric], marker='o', label=name)
        ax.set_xscale('log')
        ax.set_xlabel('chunks sampled')
        ax.set_ylabel(labels[metric])
        ax.grid(True, alpha=0.3)
    axes[-1].axis('off')
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / 'metrics_by_dataset.png', dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name, g in df.groupby('dataset'):
        g = g.sort_values('sample_size')
        ax.plot(g['sample_size'], g['top1_ratio'], marker='o', label=f'{name} top1')
        ax.plot(g['sample_size'], g['top50_ratio'], marker='x', linestyle='--', label=f'{name} top50')
    ax.set_xscale('log')
    ax.set_xlabel('chunks sampled')
    ax.set_ylabel('explained variance ratio')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(outdir / 'top_ratios.png', dpi=180)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--outdir', default='results')
    parser.add_argument('--sample-sizes', default='500,1000,2000,4000')
    parser.add_argument('--features', type=int, default=32768)
    parser.add_argument('--svd-k', type=int, default=64)
    parser.add_argument('--chunk-words', type=int, default=256)
    parser.add_argument('--min-words', type=int, default=80)
    parser.add_argument('--max-chunks-per-doc', type=int, default=2)
    parser.add_argument('--shuffle-buffer', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=13)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sample_sizes = [int(x) for x in args.sample_sizes.split(',') if x.strip()]
    max_n = max(sample_sizes)

    vectorizer = HashingVectorizer(
        n_features=args.features,
        alternate_sign=False,
        norm='l2',
        lowercase=True,
        analyzer='word',
        ngram_range=(1, 2),
        token_pattern=r'(?u)\b\w\w+\b',
        dtype=np.float64,
    )

    all_rows = []
    all_meta = []
    spectra = {}
    for spec in DATASETS:
        print(f'\n[DATASET] {spec.name}: collecting {max_n} chunks', flush=True)
        chunks, meta = collect_chunks(spec, max_n, args)
        print(f'[DATASET] {spec.name}: used {meta["used_name"]}, docs_seen={meta["docs_seen"]}, seconds={meta["seconds"]:.1f}', flush=True)
        all_meta.append(meta)
        for n in sample_sizes:
            print(f'[SVD] {spec.name} n={n}', flush=True)
            X = vectorizer.transform(chunks[:n])
            eig, total_var = centered_top_spectrum(X, args.svd_k)
            metrics = spectrum_metrics(eig, total_var)
            row = {
                'dataset': spec.name,
                'used_dataset': meta['used_name'],
                'sample_size': n,
                'features': args.features,
                'svd_k': min(args.svd_k, n - 2, args.features - 2),
                'chunk_words': args.chunk_words,
                'total_variance': total_var,
                **metrics,
            }
            all_rows.append(row)
            spectra[(spec.name, n)] = eig.tolist()
            print('[METRIC]', json.dumps(row, ensure_ascii=False), flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(outdir / 'metrics.csv', index=False)
    with open(outdir / 'dataset_meta.json', 'w') as f:
        json.dump(all_meta, f, indent=2, ensure_ascii=False)
    with open(outdir / 'top_eigenvalues.json', 'w') as f:
        json.dump({f'{k[0]}_{k[1]}': v for k, v in spectra.items()}, f, indent=2)
    plot_results(df, outdir)
    print(f'\n[DONE] wrote {outdir.resolve()}', flush=True)

if __name__ == '__main__':
    main()
