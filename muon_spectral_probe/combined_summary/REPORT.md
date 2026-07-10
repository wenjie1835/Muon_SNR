# Muon spectral-geometry probe report

## Hardware and environment

- Server: `/workspace/isotropy_rawdata` on the new Vast instance
- GPU: 2x NVIDIA RTX PRO 6000 Blackwell Workstation Edition, about 96GB each
- PyTorch: CUDA 12.8 wheel

## File check

The original raw-data isotropy files are present: `raw_text_isotropy.py`, `make_visualizations.py`, `results_8k/`, and all previous figures.

## Experiment 1: controlled linear spectral proxy

Task: matrix regression with Gaussian inputs whose covariance eigenvalues follow `lambda_i ~ i^-alpha`. This directly tests whether flatter input spectra alone make Muon outperform AdamW.

|    alpha |    adamw |     muon |   muon_advantage_loss |   muon_relative_advantage_pct |
|---------:|---------:|---------:|----------------------:|------------------------------:|
| 0.000000 | 0.000122 | 0.000197 |             -0.000075 |                    -38.074271 |
| 0.500000 | 0.000121 | 0.000190 |             -0.000069 |                    -36.164467 |
| 1.000000 | 0.000117 | 0.000171 |             -0.000055 |                    -31.855051 |
| 1.500000 | 0.000111 | 0.000215 |             -0.000105 |                    -48.678815 |
| 2.000000 | 0.000106 | 0.000160 |             -0.000054 |                    -33.726700 |

Interpretation: in this proxy task, tuned AdamW wins for every `alpha`. This does **not** support the strong claim that input covariance isotropy alone creates a Muon threshold advantage. It suggests the LLM hypothesis needs the full Transformer chain: activation geometry, gradient geometry, update geometry, and weight geometry.

## Experiment 2: tiny byte-level Transformer LM

Model: byte-level decoder-only Transformer, 4 layers, 4 heads, 256 hidden size, block size 128. Muon is applied to 2D linear weights; embeddings, positional embeddings, LM head, LayerNorm and biases use AdamW fallback. Datasets: 2MB Wikipedia, 6MB Wikipedia, 6MB mixed Wikipedia+C4+Pile-uncopyrighted. Single seed, 200 steps, LR grid AdamW `{0.0003, 0.001, 0.003, 0.006}`, Muon `{0.003, 0.01}`.

| dataset     |   adamw |   muon |   muon_advantage_loss | muon_advantage_pct_vs_adamw   |
|:------------|--------:|-------:|----------------------:|:------------------------------|
| mixed_large |  2.6229 | 2.1493 |                0.4737 | 22.04%                        |
| wiki_large  |  2.5188 | 1.9987 |                0.5202 | 26.03%                        |
| wiki_small  |  2.5354 | 1.9986 |                0.5368 | 26.86%                        |

Best-run final spectral metrics:

| dataset     | optimizer   |     lr |   val_loss |   activation_erank_norm |   activation_top10_energy |   grad_svd_entropy |   update_svd_entropy |   update_top10_energy |   weight_svd_entropy |
|:------------|:------------|-------:|-----------:|------------------------:|--------------------------:|-------------------:|---------------------:|----------------------:|---------------------:|
| mixed_large | adamw       | 0.0003 |     2.6229 |                  0.0676 |                    0.8074 |             0.6523 |               0.8202 |                0.3939 |               0.9844 |
| mixed_large | muon        | 0.0100 |     2.1493 |                  0.1152 |                    0.6448 |             0.7982 |               0.9935 |                0.0535 |               0.9812 |
| wiki_large  | adamw       | 0.0003 |     2.5188 |                  0.0573 |                    0.8497 |             0.6324 |               0.8140 |                0.4025 |               0.9844 |
| wiki_large  | muon        | 0.0100 |     1.9987 |                  0.1056 |                    0.6658 |             0.7996 |               0.9936 |                0.0536 |               0.9811 |
| wiki_small  | adamw       | 0.0003 |     2.5354 |                  0.0571 |                    0.8500 |             0.6108 |               0.8142 |                0.4010 |               0.9844 |
| wiki_small  | muon        | 0.0100 |     1.9986 |                  0.1027 |                    0.6720 |             0.8067 |               0.9938 |                0.0535 |               0.9812 |

Interpretation: the tiny-LM result supports the mechanistic part of the hypothesis: Muon produces much flatter updates, higher activation eRank, higher gradient entropy, and lower activation top-10 energy than AdamW. It also achieves lower validation loss in all three tested data regimes. However, it does **not** support the stronger threshold claim in this run, because Muon already wins on the small Wikipedia setting rather than only after a large/isotropic threshold.

## Current conclusion

- Supported: Muon actively flattens update spectra; in the tiny Transformer this correlates with higher activation/gradient spectral entropy and faster loss reduction.
- Not supported yet: a clean threshold where Muon only becomes better after the data/activation spectrum becomes sufficiently isotropic.
- Refuted in proxy form: input covariance eigenvalue flattening alone is insufficient, because AdamW wins the controlled linear proxy across all alpha values.
- Next required test: multi-seed, longer runs, matched compute/tokens, real tokenization, and explicit threshold regression using activation eRank / spectral slope as predictors of Muon advantage.

## Outputs

- `muon_spectral_probe/combined_summary/activation_erank_norm_best_runs.png`
- `muon_spectral_probe/combined_summary/activation_top10_energy_best_runs.png`
- `muon_spectral_probe/combined_summary/combined_lm_advantage.csv`
- `muon_spectral_probe/combined_summary/combined_lm_best.csv`
- `muon_spectral_probe/combined_summary/combined_lm_final_grid.csv`
- `muon_spectral_probe/combined_summary/combined_lm_logs.csv`
- `muon_spectral_probe/combined_summary/grad_svd_entropy_best_runs.png`
- `muon_spectral_probe/combined_summary/lm_muon_advantage.png`
- `muon_spectral_probe/combined_summary/synthetic_advantage.csv`
- `muon_spectral_probe/combined_summary/synthetic_best.csv`
- `muon_spectral_probe/combined_summary/synthetic_muon_advantage.png`
- `muon_spectral_probe/combined_summary/update_svd_entropy_best_runs.png`
- `muon_spectral_probe/combined_summary/update_top10_energy_best_runs.png`
- `muon_spectral_probe/combined_summary/val_loss_best_runs.png`