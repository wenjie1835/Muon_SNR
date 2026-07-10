import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import bpe_scaling_threshold as base
import chinchilla_geometry_experiments as exp


MODEL_ORDER = ["xsmall", "small1", "small2", "medium1", "medium2"]


def clone_args(args, outdir, steps):
    return SimpleNamespace(
        outdir=str(outdir),
        vocab_size=args.vocab_size,
        datasets="mixed_large",
        model_sizes="",
        seeds=args.seeds,
        steps=int(steps),
        block_size=args.block_size,
        adam_lr=args.adam_lr,
        muon_lr=args.muon_lr,
        fallback_adam_lr=args.fallback_adam_lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        eval_every=args.eval_every,
        log_every=args.eval_every,
        eval_batches=args.eval_batches,
        data_metric_chunks=args.data_metric_chunks,
        summarize_only=False,
        warmup_frac=args.warmup_frac,
        min_lr_ratio=args.min_lr_ratio,
        early_stop_patience_evals=args.early_stop_patience_evals,
        early_stop_min_delta=args.early_stop_min_delta,
        early_stop_min_fraction=args.early_stop_min_fraction,
    )


def lr_multiplier(step, total_steps, warmup_steps, min_lr_ratio):
    if warmup_steps > 0 and step <= warmup_steps:
        return max(1e-8, step / warmup_steps)
    if total_steps <= warmup_steps:
        return 1.0
    progress = min(1.0, max(0.0, (step - warmup_steps) / (total_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def set_optimizer_lr(opt, opt_name, base_lr, fallback_lr, mult):
    if opt_name == "adamw":
        for group in opt.param_groups:
            group["lr"] = base_lr * mult
    else:
        opt.muon_lr = base_lr * mult
        opt.adam_lr = fallback_lr * mult
        if opt.adam is not None:
            for group in opt.adam.param_groups:
                group["lr"] = fallback_lr * mult


def run_one_fitted(dataset, token_path, data_metrics, cfg, opt_name, seed, args, device, vocab_size, outdir):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    arr = np.load(token_path, mmap_mode="r")
    train_data, val_data = base.split_data(arr)
    model = base.TinyGPT(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
        dropout=args.dropout,
    ).to(device)
    n_params = base.count_params(model)
    if opt_name == "adamw":
        base_lr = args.adam_lr
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    else:
        base_lr = args.muon_lr
        opt = base.MuonOptimizer(
            list(model.named_parameters()),
            muon_lr=base_lr,
            adam_lr=args.fallback_adam_lr,
            weight_decay=args.weight_decay,
        )

    rows = []
    best_row = None
    best_loss = float("inf")
    wait = 0
    warmup_steps = int(max(1, round(args.steps * args.warmup_frac)))
    min_stop_step = int(round(args.steps * args.early_stop_min_fraction))
    t0 = time.time()

    def log_eval(step, train_loss=np.nan, lr_mult=np.nan, stop_reason=""):
        nonlocal best_row, best_loss, wait
        ev = base.evaluate(model, val_data, args, cfg, device, gen, args.eval_batches)
        row = {
            "dataset": dataset,
            "model_size": cfg.name,
            "n_layer": cfg.n_layer,
            "n_head": cfg.n_head,
            "n_embd": cfg.n_embd,
            "batch_size": cfg.batch_size,
            "n_params": n_params,
            "optimizer": opt_name,
            "base_lr": base_lr,
            "lr_multiplier": lr_mult,
            "seed": seed,
            "step": step,
            "train_loss": float(train_loss) if train_loss is not None else np.nan,
            "seconds": time.time() - t0,
            "max_steps": args.steps,
            "warmup_steps": warmup_steps,
            "early_stop_patience_evals": args.early_stop_patience_evals,
            "stop_reason": stop_reason,
            **data_metrics,
            **ev,
        }
        rows.append(row)
        improved = row["val_loss"] < best_loss - args.early_stop_min_delta
        if improved:
            best_loss = row["val_loss"]
            best_row = dict(row)
            wait = 0
        else:
            wait += 1
        print(
            json.dumps(
                {
                    "dataset": dataset,
                    "model_size": cfg.name,
                    "optimizer": opt_name,
                    "seed": seed,
                    "step": step,
                    "val_loss": row["val_loss"],
                    "best_loss": best_loss,
                    "wait": wait,
                    "lr_mult": lr_mult,
                }
            ),
            flush=True,
        )
        return row

    log_eval(0, lr_mult=0.0)
    final_step = 0
    stop_reason = "max_steps"
    for step in range(1, args.steps + 1):
        final_step = step
        mult = lr_multiplier(step, args.steps, warmup_steps, args.min_lr_ratio)
        set_optimizer_lr(opt, opt_name, base_lr, args.fallback_adam_lr, mult)
        xb, yb = base.get_batch(train_data, args.block_size, cfg.batch_size, device, gen)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, loss = model(xb, yb)
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            log_eval(step, train_loss=float(loss.detach().cpu()), lr_mult=mult)
            if step >= min_stop_step and wait >= args.early_stop_patience_evals:
                stop_reason = "early_stop"
                rows[-1]["stop_reason"] = stop_reason
                break

    if best_row is None:
        best_row = dict(rows[-1])
    selected = dict(best_row)
    selected.update(
        {
            "selected_as_fitted": True,
            "selected_step": best_row["step"],
            "actual_stop_step": final_step,
            "actual_stop_reason": stop_reason,
            "selected_val_loss": best_row["val_loss"],
            "final_logged_val_loss": rows[-1]["val_loss"],
            "final_minus_selected": rows[-1]["val_loss"] - best_row["val_loss"],
            "tokens_seen_selected": best_row["step"] * cfg.batch_size * args.block_size,
            "tokens_seen_actual_stop": final_step * cfg.batch_size * args.block_size,
            "trained_tokens_per_param_selected": (best_row["step"] * cfg.batch_size * args.block_size) / n_params,
        }
    )
    for row in rows:
        row.update(
            {
                "selected_step": selected["selected_step"],
                "selected_val_loss": selected["selected_val_loss"],
                "actual_stop_step": final_step,
                "actual_stop_reason": stop_reason,
                "final_minus_selected": selected["final_minus_selected"],
            }
        )
    return rows, selected


def completed_keys(log_path):
    if not log_path.exists():
        return set()
    df = pd.read_csv(log_path)
    if "selected_as_fitted" not in df.columns:
        return set()
    done = df[df["selected_as_fitted"] == True]  # noqa: E712
    return set(tuple(x) for x in done[["dataset", "model_size", "optimizer", "seed"]].values.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="muon_spectral_probe/results_model5_fitted_v1")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--model-sizes", default="xsmall,small1,small2,medium1,medium2")
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--target-d-per-n", type=float, default=20.0)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--adam-lr", type=float, default=3e-4)
    parser.add_argument("--muon-lr", type=float, default=1e-2)
    parser.add_argument("--fallback-adam-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=5)
    parser.add_argument("--data-metric-chunks", type=int, default=1024)
    parser.add_argument("--warmup-frac", type=float, default=0.03)
    parser.add_argument("--min-lr-ratio", type=float, default=0.02)
    parser.add_argument("--early-stop-patience-evals", type=int, default=12)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.001)
    parser.add_argument("--early-stop-min-fraction", type=float, default=0.25)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, token_paths, token_meta = exp.prepare_tokenizer_and_data(outdir, args.vocab_size)
    vocab_size = tokenizer.get_vocab_size()
    data_metrics = base.token_data_metrics(
        token_paths["mixed_large"],
        vocab_size,
        args.block_size,
        max_chunks=args.data_metric_chunks,
        device=device.type,
    )
    sizes = [s for s in args.model_sizes.split(",") if s]
    seeds = [int(s) for s in args.seeds.split(",") if s]
    log_path = outdir / "model5_fitted_logs.csv"
    selected_path = outdir / "model5_fitted_selected.csv"
    rows = pd.read_csv(log_path).to_dict("records") if log_path.exists() else []
    selected_rows = pd.read_csv(selected_path).to_dict("records") if selected_path.exists() else []
    done = completed_keys(selected_path)

    for size in sizes:
        cfg = exp.SCALE_MODEL_CONFIGS[size]
        max_steps, n_params, planned_tokens = exp.chinchilla_steps(
            cfg, vocab_size, args.block_size, args.target_d_per_n
        )
        run_args = clone_args(args, outdir, max_steps)
        for seed in seeds:
            for opt_name in ["adamw", "muon"]:
                key = ("mixed_large", cfg.name, opt_name, seed)
                if key in done:
                    print("SKIP", key, flush=True)
                    continue
                print(
                    f"RUN dataset=mixed_large size={cfg.name} opt={opt_name} seed={seed} max_steps={max_steps}",
                    flush=True,
                )
                part, selected = run_one_fitted(
                    "mixed_large",
                    token_paths["mixed_large"],
                    data_metrics,
                    cfg,
                    opt_name,
                    seed,
                    run_args,
                    device,
                    vocab_size,
                    outdir,
                )
                for row in part:
                    row.update(
                        {
                            "experiment": "model5_fitted",
                            "target_d_per_n": args.target_d_per_n,
                            "planned_steps": max_steps,
                            "planned_trained_tokens": planned_tokens,
                            "unique_tokens": token_meta["mixed_large"]["tokens"],
                        }
                    )
                selected.update(
                    {
                        "experiment": "model5_fitted",
                        "target_d_per_n": args.target_d_per_n,
                        "planned_steps": max_steps,
                        "planned_trained_tokens": planned_tokens,
                        "unique_tokens": token_meta["mixed_large"]["tokens"],
                    }
                )
                rows.extend(part)
                selected_rows.append(selected)
                pd.DataFrame(rows).to_csv(log_path, index=False)
                pd.DataFrame(selected_rows).to_csv(selected_path, index=False)

    (outdir / "config.json").write_text(json.dumps(vars(args), indent=2))
    print("WROTE", outdir.resolve(), flush=True)


if __name__ == "__main__":
    main()
