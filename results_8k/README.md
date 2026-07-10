# Raw text isotropy probe

This experiment tests whether larger raw text samples become less dominated by a small number of principal directions in a fixed, non-trained feature space.

## Data

- Wikipedia: `wikimedia/wikipedia`, config `20231101.en`, split `train`
- C4: `allenai/c4`, config `en`, split `train`
- Pile-like corpus: `monology/pile-uncopyrighted`, split `train`

The original `EleutherAI/pile` loader is an old Hugging Face dataset script and is disabled by `datasets 5.x`, so the run uses the public uncopyrighted Pile derivative rather than the original full Pile train split.

## Feature space

- Unit: 256-word text chunks, minimum 80 words
- Up to 2 chunks per source document
- Fixed `HashingVectorizer`
- Word unigrams + bigrams
- 32,768 hash dimensions
- L2-normalized rows
- No IDF, no trained tokenizer-specific embedding, no model-trained representation

## Spectral measurement

For each dataset and sample size, the script forms a sparse matrix `X` of chunks by n-gram hash features, centers it implicitly, then computes the top 64 singular values with `scipy.sparse.linalg.svds`.

Reported ratios are eigenvalue mass divided by total centered variance:

- `top1_ratio`
- `top10_ratio`
- `top50_ratio`
- `topk_ratio`, where k = 64
- `power_law_slope_topk`, a log-log slope over the top 64 eigenvalues

## Main result, 1000 -> 8000 chunks

| dataset | top1 change | top10 change | top50 change | top64 change | tail after top64, 1000 | tail after top64, 8000 |
|---|---:|---:|---:|---:|---:|---:|
| Wikipedia | -8.49% | -5.84% | -14.82% | -17.22% | 0.67 | 0.73 |
| C4 | +3.64% | -5.89% | -15.24% | -17.84% | 0.68 | 0.74 |
| Pile uncopyrighted | -2.04% | -4.77% | -15.74% | -18.37% | 0.69 | 0.75 |

Interpretation: across all three corpora, as sample size grows, the top 50/64 principal directions explain a smaller fraction of the centered raw n-gram variance. This supports the weaker and more defensible version of the isotropy hypothesis: larger samples expose more long-tail raw-text directions and reduce the dominance of a small top eigenspace.

Caveat: the top-k log-log slope becomes more negative in these runs. That metric alone should not be read as “spectral decay weakens.” The stronger evidence here is the falling top-k explained variance and rising variance mass outside the top 64 directions.

## Reproduce

```bash
cd /workspace/isotropy_rawdata
source /venv/main/bin/activate
python raw_text_isotropy.py \
  --outdir results_8k \
  --sample-sizes 1000,2000,4000,8000 \
  --features 32768 \
  --svd-k 64 \
  --shuffle-buffer 8000
```

Outputs:

- `metrics.csv`
- `summary_changes.csv`
- `dataset_meta.json`
- `top_eigenvalues.json`
- `metrics_by_dataset.png`
- `top_ratios.png`
