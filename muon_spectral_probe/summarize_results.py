from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base = Path('muon_spectral_probe')
out = base / 'combined_summary'
out.mkdir(exist_ok=True)

lm1 = pd.read_csv(base/'results_tiny_lm_v1'/'lm_spectral_logs.csv')
extra = pd.read_csv(base/'results_tiny_lm_adam_extra'/'lm_spectral_logs.csv')
lm = pd.concat([lm1, extra], ignore_index=True)
lm.to_csv(out/'combined_lm_logs.csv', index=False)
final = lm.sort_values('step').groupby(['dataset','optimizer','lr'], as_index=False).tail(1)
final.to_csv(out/'combined_lm_final_grid.csv', index=False)
best = final.sort_values('val_loss').groupby(['dataset','optimizer'], as_index=False).first()
best.to_csv(out/'combined_lm_best.csv', index=False)
pivot = best.pivot(index='dataset', columns='optimizer', values='val_loss').reset_index()
pivot['muon_advantage_loss'] = pivot['adamw'] - pivot['muon']
pivot['muon_advantage_pct_vs_adamw'] = (pivot['adamw']/pivot['muon'] - 1)*100
pivot.to_csv(out/'combined_lm_advantage.csv', index=False)

syn_best = pd.read_csv(base/'results_synthetic_v1'/'best_by_alpha_optimizer.csv')
syn_adv = pd.read_csv(base/'results_synthetic_v1'/'advantage_by_alpha.csv')
syn_best.to_csv(out/'synthetic_best.csv', index=False)
syn_adv.to_csv(out/'synthetic_advantage.csv', index=False)

# Best-run curves only.
best_keys = set((r.dataset, r.optimizer, float(r.lr)) for r in best.itertuples())
best_logs = lm[lm.apply(lambda r: (r['dataset'], r['optimizer'], float(r['lr'])) in best_keys, axis=1)]

for metric, ylabel in [
    ('val_loss','validation loss'),
    ('activation_erank_norm','activation normalized eRank'),
    ('activation_top10_energy','activation top-10 energy'),
    ('update_svd_entropy','update SVD entropy'),
    ('update_top10_energy','update top-10 energy'),
    ('grad_svd_entropy','gradient SVD entropy'),
]:
    plt.figure(figsize=(9,5.5))
    for (dataset,opt), g in best_logs.groupby(['dataset','optimizer']):
        g = g.sort_values('step')
        ls = '-' if opt == 'muon' else '--'
        plt.plot(g.step, g[metric], marker='o', markersize=2.5, linestyle=ls, label=f'{dataset} {opt}')
    if metric == 'val_loss':
        plt.yscale('log')
    plt.xlabel('step')
    plt.ylabel(ylabel)
    plt.title(ylabel)
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(out/f'{metric}_best_runs.png', dpi=180)
    plt.close()

plt.figure(figsize=(7.5,4.8))
plt.axhline(0,color='black',linewidth=1)
plt.bar(pivot.dataset, pivot.muon_advantage_loss, color=['#2f6f9f','#c6533c','#4f8f5b'])
plt.ylabel('AdamW best val loss - Muon best val loss')
plt.title('Positive Means Muon Wins')
plt.xticks(rotation=12)
plt.tight_layout()
plt.savefig(out/'lm_muon_advantage.png', dpi=180)
plt.close()

plt.figure(figsize=(7.5,4.8))
plt.axhline(0,color='black',linewidth=1)
plt.plot(syn_adv.alpha, syn_adv.muon_advantage_loss, marker='o')
plt.xlabel('input covariance spectral decay alpha')
plt.ylabel('AdamW best loss - Muon best loss')
plt.title('Synthetic Linear Proxy: Positive Means Muon Wins')
plt.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig(out/'synthetic_muon_advantage.png', dpi=180)
plt.close()

# Markdown report.
lines = []
lines.append('# Muon spectral-geometry probe report')
lines.append('')
lines.append('## Hardware and environment')
lines.append('')
lines.append('- Server: `/workspace/isotropy_rawdata` on the new Vast instance')
lines.append('- GPU: 2x NVIDIA RTX PRO 6000 Blackwell Workstation Edition, about 96GB each')
lines.append('- PyTorch: CUDA 12.8 wheel')
lines.append('')
lines.append('## File check')
lines.append('')
lines.append('The original raw-data isotropy files are present: `raw_text_isotropy.py`, `make_visualizations.py`, `results_8k/`, and all previous figures.')
lines.append('')
lines.append('## Experiment 1: controlled linear spectral proxy')
lines.append('')
lines.append('Task: matrix regression with Gaussian inputs whose covariance eigenvalues follow `lambda_i ~ i^-alpha`. This directly tests whether flatter input spectra alone make Muon outperform AdamW.')
lines.append('')
lines.append(syn_adv.to_markdown(index=False, floatfmt='.6f'))
lines.append('')
lines.append('Interpretation: in this proxy task, tuned AdamW wins for every `alpha`. This does **not** support the strong claim that input covariance isotropy alone creates a Muon threshold advantage. It suggests the LLM hypothesis needs the full Transformer chain: activation geometry, gradient geometry, update geometry, and weight geometry.')
lines.append('')
lines.append('## Experiment 2: tiny byte-level Transformer LM')
lines.append('')
lines.append('Model: byte-level decoder-only Transformer, 4 layers, 4 heads, 256 hidden size, block size 128. Muon is applied to 2D linear weights; embeddings, positional embeddings, LM head, LayerNorm and biases use AdamW fallback. Datasets: 2MB Wikipedia, 6MB Wikipedia, 6MB mixed Wikipedia+C4+Pile-uncopyrighted. Single seed, 200 steps, LR grid AdamW `{0.0003, 0.001, 0.003, 0.006}`, Muon `{0.003, 0.01}`.')
lines.append('')
show = pivot.copy()
show['adamw'] = show['adamw'].map(lambda x: f'{x:.4f}')
show['muon'] = show['muon'].map(lambda x: f'{x:.4f}')
show['muon_advantage_loss'] = show['muon_advantage_loss'].map(lambda x: f'{x:.4f}')
show['muon_advantage_pct_vs_adamw'] = show['muon_advantage_pct_vs_adamw'].map(lambda x: f'{x:.2f}%')
lines.append(show.to_markdown(index=False))
lines.append('')
lines.append('Best-run final spectral metrics:')
lines.append('')
cols = ['dataset','optimizer','lr','val_loss','activation_erank_norm','activation_top10_energy','grad_svd_entropy','update_svd_entropy','update_top10_energy','weight_svd_entropy']
final_best = best[cols].sort_values(['dataset','optimizer']).copy()
lines.append(final_best.to_markdown(index=False, floatfmt='.4f'))
lines.append('')
lines.append('Interpretation: the tiny-LM result supports the mechanistic part of the hypothesis: Muon produces much flatter updates, higher activation eRank, higher gradient entropy, and lower activation top-10 energy than AdamW. It also achieves lower validation loss in all three tested data regimes. However, it does **not** support the stronger threshold claim in this run, because Muon already wins on the small Wikipedia setting rather than only after a large/isotropic threshold.')
lines.append('')
lines.append('## Current conclusion')
lines.append('')
lines.append('- Supported: Muon actively flattens update spectra; in the tiny Transformer this correlates with higher activation/gradient spectral entropy and faster loss reduction.')
lines.append('- Not supported yet: a clean threshold where Muon only becomes better after the data/activation spectrum becomes sufficiently isotropic.')
lines.append('- Refuted in proxy form: input covariance eigenvalue flattening alone is insufficient, because AdamW wins the controlled linear proxy across all alpha values.')
lines.append('- Next required test: multi-seed, longer runs, matched compute/tokens, real tokenization, and explicit threshold regression using activation eRank / spectral slope as predictors of Muon advantage.')
lines.append('')
lines.append('## Outputs')
lines.append('')
for p in sorted(out.iterdir()):
    lines.append(f'- `{p}`')
(out/'REPORT.md').write_text('\n'.join(lines))

print('LM advantage')
print(pivot.to_string(index=False))
print('\nBest final rows')
print(best[['dataset','optimizer','lr','val_loss','activation_erank_norm','update_svd_entropy','update_top10_energy','grad_svd_entropy']].to_string(index=False))
print('\nSynthetic advantage')
print(syn_adv.to_string(index=False))
print('WROTE', out.resolve())
