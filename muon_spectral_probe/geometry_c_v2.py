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


CASE_SPECS = {
    "small": {
        "source": "wiki_small",
        "model": "small1",
        "prefix": "small_wiki",
    },
    "large": {
        "source": "mixed_large",
        "model": "medium2",
        "prefix": "large_mixed",
    },
}


def sample_unigram_variant(token_path, vocab_size, alpha, seed, out_path):
    if out_path.exists():
        return out_path
    arr = np.load(token_path, mmap_mode="r")
    counts = np.bincount(np.asarray(arr, dtype=np.int64), minlength=vocab_size).astype(np.float64)
    counts[:4] = 0.0
    probs = np.power(counts + 1e-9, alpha)
    probs = probs / probs.sum()
    rng = np.random.default_rng(seed)
    sampled = rng.choice(np.arange(vocab_size), size=len(arr), replace=True, p=probs)
    sampled = sampled.astype(np.uint16 if vocab_size <= 65535 else np.int32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, sampled)
    return out_path


def save_original_variant(token_path, out_path):
    if out_path.exists():
        return out_path
    arr = np.load(token_path, mmap_mode="r")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, np.asarray(arr, dtype=np.uint16 if int(arr.max()) <= 65535 else np.int32))
    return out_path


def prepare_case_variants(outdir, token_paths, vocab_size, case, seed):
    spec = CASE_SPECS[case]
    source = spec["source"]
    prefix = spec["prefix"]
    variant_dir = outdir / "geometry_c_v2_variants"
    src_path = token_paths[source]
    paths = {
        f"{prefix}_iso_minus_a2": sample_unigram_variant(
            src_path, vocab_size, 2.0, seed, variant_dir / f"{prefix}_iso_minus_a2.npy"
        ),
        f"{prefix}_original": save_original_variant(src_path, variant_dir / f"{prefix}_original.npy"),
        f"{prefix}_iso_plus_a025": sample_unigram_variant(
            src_path, vocab_size, 0.25, seed, variant_dir / f"{prefix}_iso_plus_a025.npy"
        ),
    }
    meta = {}
    for name, path in paths.items():
        arr = np.load(path, mmap_mode="r")
        meta[name] = {"unique_tokens": int(len(arr)), "source": source}
        if "iso_minus" in name:
            meta[name].update({"intervention": "isotropy_decrease", "unigram_alpha": 2.0})
        elif "iso_plus" in name:
            meta[name].update({"intervention": "isotropy_increase", "unigram_alpha": 0.25})
        else:
            meta[name].update({"intervention": "original", "unigram_alpha": 1.0})
    return paths, meta


def validate_geometry(paths, vocab_size, block_size, chunks, device):
    rows = []
    for name, path in paths.items():
        metrics = base.token_data_metrics(path, vocab_size, block_size, max_chunks=chunks, device=device.type)
        row = {"dataset": name, **metrics}
        rows.append(row)
    by_name = {r["dataset"]: r for r in rows}
    return rows, by_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["small", "large"], required=True)
    parser.add_argument("--root", default="muon_spectral_probe")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--target-d-per-n", type=float, default=20.0)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--adam-lr", type=float, default=3e-4)
    parser.add_argument("--muon-lr", type=float, default=1e-2)
    parser.add_argument("--fallback-adam-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=5)
    parser.add_argument("--data-metric-chunks", type=int, default=1024)
    parser.add_argument("--variant-seed", type=int, default=123)
    args = parser.parse_args()

    root = Path(args.root)
    outdir = root / f"results_geometry_c_v2_{args.case}"
    outdir.mkdir(parents=True, exist_ok=True)
    tokenizer, token_paths, _ = exp.prepare_tokenizer_and_data(outdir, args.vocab_size)
    vocab_size = tokenizer.get_vocab_size()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variant_paths, variant_meta = prepare_case_variants(outdir, token_paths, vocab_size, args.case, args.variant_seed)
    metrics_rows, by_name = validate_geometry(
        variant_paths, vocab_size, args.block_size, args.data_metric_chunks, device
    )
    (outdir / "geometry_validation.json").write_text(json.dumps(metrics_rows, indent=2))

    prefix = CASE_SPECS[args.case]["prefix"]
    minus = by_name[f"{prefix}_iso_minus_a2"]["data_svd_entropy"]
    original = by_name[f"{prefix}_original"]["data_svd_entropy"]
    plus = by_name[f"{prefix}_iso_plus_a025"]["data_svd_entropy"]
    if not (minus < original < plus):
        raise RuntimeError(
            f"Spectral entropy intervention failed: minus={minus:.4f}, original={original:.4f}, plus={plus:.4f}"
        )

    cfg = exp.SCALE_MODEL_CONFIGS[CASE_SPECS[args.case]["model"]]
    steps, n_params, trained_tokens = exp.chinchilla_steps(
        cfg, vocab_size, args.block_size, args.target_d_per_n
    )
    seeds = [int(s) for s in args.seeds.split(",") if s]
    specs = []
    for dataset in [f"{prefix}_iso_minus_a2", f"{prefix}_original", f"{prefix}_iso_plus_a025"]:
        meta = variant_meta[dataset]
        specs.append(
            {
                "dataset": dataset,
                "cfg": cfg,
                "steps": steps,
                "seeds": seeds,
                "extra": {
                    "experiment": "geometry_c_v2",
                    "scale_axis": "intervention",
                    "intervention": meta["intervention"],
                    "source_dataset": meta["source"],
                    "unigram_alpha": meta["unigram_alpha"],
                    "planned_n_params": n_params,
                    "planned_trained_tokens": trained_tokens,
                    "geometry_case": args.case,
                },
            }
        )

    print(
        json.dumps(
            {
                "case": args.case,
                "device": str(device),
                "model": cfg.name,
                "steps": steps,
                "n_params": n_params,
                "entropy_order": {"minus": minus, "original": original, "plus": plus},
            },
            sort_keys=True,
        ),
        flush=True,
    )
    exp.run_specs(outdir, specs, variant_paths, vocab_size, args, device, token_meta=variant_meta)
    print("WROTE", outdir.resolve(), flush=True)


if __name__ == "__main__":
    main()
