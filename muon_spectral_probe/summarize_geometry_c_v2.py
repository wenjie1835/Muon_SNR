from pathlib import Path
import json

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("muon_spectral_probe")
OUT = ROOT / "results_extended_summary_v1" / "geometry_c_v2"
OUT.mkdir(parents=True, exist_ok=True)
BLOCK = 128

DIRS = {
    "small": ROOT / "results_geometry_c_v2_small",
    "large": ROOT / "results_geometry_c_v2_large",
}

ORDER = [
    "small_wiki_iso_minus_a2",
    "small_wiki_original",
    "small_wiki_iso_plus_a025",
    "large_mixed_iso_minus_a2",
    "large_mixed_original",
    "large_mixed_iso_plus_a025",
]

LABELS = {
    "small_wiki_iso_minus_a2": "small iso-\nalpha=2",
    "small_wiki_original": "small original",
    "small_wiki_iso_plus_a025": "small iso+\nalpha=.25",
    "large_mixed_iso_minus_a2": "large iso-\nalpha=2",
    "large_mixed_original": "large original",
    "large_mixed_iso_plus_a025": "large iso+\nalpha=.25",
}


def load_logs():
    frames = []
    for case, path in DIRS.items():
        df = pd.read_csv(path / "bpe_scaling_logs.csv")
        df["case"] = case
        df["tokens_seen"] = df["step"] * df["batch_size"] * BLOCK
        df["approx_train_flops_6N"] = 6.0 * df["n_params"] * df["tokens_seen"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_validation():
    rows = []
    for case, path in DIRS.items():
        data = json.loads((path / "geometry_validation.json").read_text())
        for row in data:
            row = dict(row)
            row["case"] = case
            rows.append(row)
    df = pd.DataFrame(rows)
    df["dataset"] = pd.Categorical(df["dataset"], categories=ORDER, ordered=True)
    df = df.sort_values("dataset")
    df.to_csv(OUT / "geometry_validation_metrics.csv", index=False)
    return df


def first_reach(curve, target):
    g = curve.sort_values("step")
    prev = None
    for _, row in g.iterrows():
        if row["val_loss"] <= target:
            if prev is None or prev["val_loss"] <= target:
                return {
                    "reached": True,
                    "step": float(row["step"]),
                    "tokens_seen": float(row["tokens_seen"]),
                    "approx_train_flops_6N": float(row["approx_train_flops_6N"]),
                    "seconds": float(row["seconds"]),
                    "val_loss": float(row["val_loss"]),
                }
            denom = prev["val_loss"] - row["val_loss"]
            frac = 0.0 if abs(denom) < 1e-12 else (prev["val_loss"] - target) / denom
            frac = float(np.clip(frac, 0, 1))
            out = {"reached": True, "val_loss": float(target)}
            for key in ["step", "tokens_seen", "approx_train_flops_6N", "seconds"]:
                out[key] = float(prev[key] + frac * (row[key] - prev[key]))
            return out
        prev = row
    last = g.sort_values("step").tail(1).iloc[0]
    return {
        "reached": False,
        "step": float(last["step"]),
        "tokens_seen": float(last["tokens_seen"]),
        "approx_train_flops_6N": float(last["approx_train_flops_6N"]),
        "seconds": float(last["seconds"]),
        "val_loss": float(last["val_loss"]),
    }


def derive_efficiency(logs, target_mode):
    rows = []
    for (dataset, seed), g in logs.groupby(["dataset", "seed"]):
        adam = g[g.optimizer == "adamw"].sort_values("step")
        if target_mode == "final":
            target = float(adam.tail(1).iloc[0]["val_loss"])
        elif target_mode == "best":
            target = float(adam["val_loss"].min())
        else:
            raise ValueError(target_mode)
        hits = {}
        for opt in ["adamw", "muon"]:
            hits[opt] = first_reach(g[g.optimizer == opt], target)
        a = hits["adamw"]
        m = hits["muon"]
        if a["tokens_seen"] == 0 and m["tokens_seen"] == 0 and a["reached"] and m["reached"]:
            status = "target_met_at_initialization"
            ratio = np.nan
            upper_bound = np.nan
        elif m["reached"] and m["tokens_seen"] > 0:
            status = "exact"
            ratio = a["tokens_seen"] / m["tokens_seen"]
            upper_bound = np.nan
        elif (not m["reached"]) and m["tokens_seen"] > 0:
            status = "muon_not_reached"
            ratio = np.nan
            upper_bound = a["tokens_seen"] / m["tokens_seen"]
        else:
            status = "undefined"
            ratio = np.nan
            upper_bound = np.nan
        rows.append(
            {
                "target_mode": target_mode,
                "dataset": dataset,
                "seed": int(seed),
                "target_loss": target,
                "adamw_reached": a["reached"],
                "muon_reached": m["reached"],
                "adamw_tokens": a["tokens_seen"],
                "muon_tokens_or_budget": m["tokens_seen"],
                "adamw_flops": a["approx_train_flops_6N"],
                "muon_flops_or_budget": m["approx_train_flops_6N"],
                "adamw_seconds": a["seconds"],
                "muon_seconds_or_budget": m["seconds"],
                "token_efficiency_ratio": ratio,
                "ratio_upper_bound": upper_bound,
                "status": status,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"efficiency_by_seed_{target_mode}_target.csv", index=False)
    agg_rows = []
    for dataset, g in df.groupby("dataset"):
        exact = g[g.status == "exact"]["token_efficiency_ratio"].dropna()
        ub = g[g.status == "muon_not_reached"]["ratio_upper_bound"].dropna()
        agg_rows.append(
            {
                "target_mode": target_mode,
                "dataset": dataset,
                "n": len(g),
                "exact_n": int((g.status == "exact").sum()),
                "muon_unreached_n": int((g.status == "muon_not_reached").sum()),
                "target_at_init_n": int((g.status == "target_met_at_initialization").sum()),
                "mean_ratio_exact": float(exact.mean()) if len(exact) else np.nan,
                "sem_ratio_exact": float(exact.sem()) if len(exact) > 1 else np.nan,
                "mean_upper_bound_unreached": float(ub.mean()) if len(ub) else np.nan,
                "mean_adamw_tokens": float(g["adamw_tokens"].mean()),
                "mean_muon_tokens_or_budget": float(g["muon_tokens_or_budget"].mean()),
                "mean_adamw_flops": float(g["adamw_flops"].mean()),
                "mean_muon_flops_or_budget": float(g["muon_flops_or_budget"].mean()),
                "mean_adamw_seconds": float(g["adamw_seconds"].mean()),
                "mean_muon_seconds_or_budget": float(g["muon_seconds_or_budget"].mean()),
            }
        )
    agg = pd.DataFrame(agg_rows)
    agg["dataset"] = pd.Categorical(agg["dataset"], categories=ORDER, ordered=True)
    agg = agg.sort_values("dataset")
    agg.to_csv(OUT / f"efficiency_aggregate_{target_mode}_target.csv", index=False)
    return df, agg


def plot_validation(df):
    metrics = [
        ("data_svd_entropy", "Data SVD entropy"),
        ("data_erank_norm", "Data normalized eRank"),
        ("data_top10_energy", "Top-10 energy"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    x = np.arange(len(df))
    labels = [LABELS[str(d)] for d in df["dataset"]]
    for ax, (metric, title) in zip(axes, metrics):
        ax.bar(x, df[metric].astype(float), color="#4C78A8", alpha=0.85)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle("Geometry C v2: intervention validation by data spectrum", y=1.04)
    fig.tight_layout()
    fig.savefig(OUT / "geometry_c_v2_spectrum_validation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_ratio(agg, target_mode):
    fig, ax = plt.subplots(figsize=(11, 4.9))
    x = np.arange(len(agg))
    y = agg["mean_ratio_exact"].astype(float).values
    ub = agg["mean_upper_bound_unreached"].astype(float).values
    y_plot = y.copy()
    y_plot[~np.isfinite(y_plot)] = ub[~np.isfinite(y_plot)]
    bars = ax.bar(x, y_plot, color="#4C78A8", alpha=0.85)
    for i, (bar, yy, row) in enumerate(zip(bars, y_plot, agg.to_dict("records"))):
        if row["muon_unreached_n"] > 0:
            bar.set_hatch("//")
            ax.text(i, yy, f"<={yy:.2f}\n{int(row['exact_n'])}/{int(row['n'])}", ha="center", va="bottom", fontsize=8, color="crimson")
        elif row["target_at_init_n"] > 0 and row["exact_n"] == 0:
            bar.set_color("#B8B8B8")
            ax.text(i, 1.0, "N/A\ninit", ha="center", va="bottom", fontsize=8, color="dimgray")
        elif np.isfinite(yy):
            ax.text(i, yy, f"{yy:.2f}", ha="center", va="bottom", fontsize=8)
    err = agg["sem_ratio_exact"].astype(float).values
    for i, (yy, ee) in enumerate(zip(y, err)):
        if np.isfinite(yy) and np.isfinite(ee):
            ax.errorbar(i, yy, yerr=ee, color="black", capsize=3, lw=1)
    ax.axhline(1.0, color="black", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[str(d)] for d in agg["dataset"]], rotation=25, ha="right")
    ax.set_ylabel("AdamW tokens / Muon tokens")
    ax.set_title(f"Geometry C v2: token efficiency ratio ({target_mode} target)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(OUT / f"geometry_c_v2_token_efficiency_ratio_{target_mode}_target.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_cost_bars(agg, target_mode):
    metrics = [
        ("mean_adamw_tokens", "mean_muon_tokens_or_budget", "Tokens to target"),
        ("mean_adamw_flops", "mean_muon_flops_or_budget", "Approx FLOPs to target"),
        ("mean_adamw_seconds", "mean_muon_seconds_or_budget", "Seconds to target"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    x = np.arange(len(agg))
    width = 0.36
    labels = [LABELS[str(d)] for d in agg["dataset"]]
    for ax, (a_col, m_col, title) in zip(axes, metrics):
        ax.bar(x - width / 2, agg[a_col].astype(float), width=width, label="AdamW", color="#4C78A8", alpha=0.85)
        bars = ax.bar(x + width / 2, agg[m_col].astype(float), width=width, label="Muon/budget", color="#F58518", alpha=0.85)
        for i, (bar, row) in enumerate(zip(bars, agg.to_dict("records"))):
            if row["muon_unreached_n"] > 0:
                bar.set_hatch("//")
            elif row["target_at_init_n"] > 0 and row["exact_n"] == 0:
                bar.set_color("#B8B8B8")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"Geometry C v2: cost to AdamW {target_mode} loss target", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT / f"geometry_c_v2_tokens_flops_time_{target_mode}_target.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def pareto_mask(df):
    vals = df[["approx_train_flops_6N", "seconds", "val_loss"]].values
    keep = np.ones(len(df), dtype=bool)
    for i, v in enumerate(vals):
        dominates = np.all(vals <= v + 1e-12, axis=1) & np.any(vals < v - 1e-12, axis=1)
        keep[i] = not dominates.any()
    return keep


def plot_pareto(logs):
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    axes = axes.ravel()
    for ax, dataset in zip(axes, ORDER):
        sub = logs[logs.dataset == dataset]
        mean = sub.groupby(["optimizer", "step"], as_index=False).agg(
            val_loss=("val_loss", "mean"),
            approx_train_flops_6N=("approx_train_flops_6N", "mean"),
            seconds=("seconds", "mean"),
        )
        p = mean.loc[pareto_mask(mean.reset_index(drop=True))]
        for opt, color, marker in [("adamw", "#4C78A8", "o"), ("muon", "#F58518", "s")]:
            g = mean[mean.optimizer == opt].sort_values("approx_train_flops_6N")
            ax.plot(g.approx_train_flops_6N, g.seconds, marker=marker, color=color, lw=1.8, ms=4, label=opt)
        ax.scatter(p.approx_train_flops_6N, p.seconds, facecolors="none", edgecolors="red", s=95, linewidths=1.4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(LABELS[dataset], fontsize=10)
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.supxlabel("Approx train FLOPs (6 * params * tokens)")
    fig.supylabel("Wall-clock seconds")
    fig.suptitle("Geometry C v2: per-condition compute-time Pareto diagnostics", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "geometry_c_v2_compute_time_pareto_by_condition.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


logs = load_logs()
validation = load_validation()
plot_validation(validation)
for mode in ["final", "best"]:
    _, agg = derive_efficiency(logs, mode)
    plot_ratio(agg, mode)
    plot_cost_bars(agg, mode)
plot_pareto(logs)

print("WROTE", OUT.resolve())
print("\nVALIDATION")
print(validation[["dataset", "data_svd_entropy", "data_erank_norm", "data_top10_energy", "data_slope"]].to_string(index=False))
for mode in ["final", "best"]:
    agg = pd.read_csv(OUT / f"efficiency_aggregate_{mode}_target.csv")
    print(f"\nEFFICIENCY {mode}")
    print(agg.to_string(index=False))
