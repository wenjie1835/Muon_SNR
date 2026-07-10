from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("muon_spectral_probe")
EFF = ROOT / "results_extended_summary_v1" / "efficiency_metrics"
GEO = ROOT / "results_extended_summary_v1" / "geometry_c_v2"

LABELS_A = {
    "data_128k": "128k",
    "data_256k": "256k",
    "data_512k": "512k",
    "data_1m": "1M",
    "data_full": "full",
}
ORDER_A = ["data_128k", "data_256k", "data_512k", "data_1m", "data_full"]

LABELS_C = {
    "small_wiki_original": "small original",
    "small_wiki_iso_plus_a025": "small iso+",
    "large_mixed_iso_minus_a2": "large iso-",
    "large_mixed_original": "large original",
}
ORDER_C = [
    "small_wiki_original",
    "small_wiki_iso_plus_a025",
    "large_mixed_iso_minus_a2",
    "large_mixed_original",
]


def ratio_y(row):
    exact = row.get("mean_ratio_exact", np.nan)
    ub = row.get("mean_upper_bound_unreached", np.nan)
    if np.isfinite(exact):
        return exact
    return ub


def is_censored(row):
    return row.get("muon_unreached_n", 0) > 0


def plot_ratio(df, order, labels, title, out_path):
    df = df.copy().set_index("condition").reindex(order).reset_index()
    x = np.arange(len(df))
    y = np.array([ratio_y(r) for r in df.to_dict("records")], dtype=float)
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    bars = ax.bar(x, y, color="#4C78A8", alpha=0.88)
    for i, (bar, yy, row) in enumerate(zip(bars, y, df.to_dict("records"))):
        if is_censored(row):
            bar.set_hatch("//")
            if np.isfinite(yy):
                ax.text(i, yy, f"<={yy:.2f}", ha="center", va="bottom", fontsize=9, color="crimson")
        elif row.get("target_at_init_n", 0) > 0 and row.get("exact_n", 0) == 0:
            bar.set_color("#B8B8B8")
            ax.text(i, 1.0, "N/A", ha="center", va="bottom", fontsize=9, color="dimgray")
        elif np.isfinite(yy):
            ax.text(i, yy, f"{yy:.2f}", ha="center", va="bottom", fontsize=9)
    err = df.get("sem_ratio_exact", pd.Series([np.nan] * len(df))).astype(float).values
    exact_y = df.get("mean_ratio_exact", pd.Series([np.nan] * len(df))).astype(float).values
    for i, (yy, ee, row) in enumerate(zip(exact_y, err, df.to_dict("records"))):
        if np.isfinite(yy) and np.isfinite(ee) and not is_censored(row):
            ax.errorbar(i, yy, yerr=ee, color="black", capsize=3, lw=1)
    ax.axhline(1.0, color="black", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[k] for k in order], rotation=18, ha="right")
    ax.set_ylabel("AdamW tokens / Muon tokens")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_c_costs(df, out_path):
    df = df.copy().set_index("dataset").reindex(ORDER_C).reset_index()
    x = np.arange(len(df))
    width = 0.36
    metrics = [
        ("mean_adamw_tokens", "mean_muon_tokens_or_budget", "Tokens to target"),
        ("mean_adamw_flops", "mean_muon_flops_or_budget", "Approx FLOPs to target"),
        ("mean_adamw_seconds", "mean_muon_seconds_or_budget", "Seconds to target"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (adam_col, muon_col, title) in zip(axes, metrics):
        ax.bar(x - width / 2, df[adam_col].astype(float), width=width, color="#4C78A8", alpha=0.88, label="AdamW")
        muon_bars = ax.bar(x + width / 2, df[muon_col].astype(float), width=width, color="#F58518", alpha=0.88, label="Muon")
        for bar, row in zip(muon_bars, df.to_dict("records")):
            if is_censored(row):
                bar.set_hatch("//")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS_C[k] for k in ORDER_C], rotation=18, ha="right")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Experiment C v2: cost to AdamW best-loss target", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    abc = pd.read_csv(EFF / "ABC_token_efficiency_ratio_aggregate.csv")
    a = abc[abc["experiment_group"] == "A_data_scale"].rename(columns={"condition": "condition"}).copy()
    plot_ratio(
        a,
        ORDER_A,
        LABELS_A,
        "Experiment A: token efficiency vs data scale",
        EFF / "A_data_scale_token_efficiency_ratio_clean.png",
    )

    c = pd.read_csv(GEO / "efficiency_aggregate_best_target.csv")
    c_ratio = c.rename(columns={"dataset": "condition"}).copy()
    plot_ratio(
        c_ratio,
        ORDER_C,
        LABELS_C,
        "Experiment C v2: token efficiency under selected geometry interventions",
        GEO / "geometry_c_v2_token_efficiency_ratio_best_target_clean.png",
    )
    plot_c_costs(c, GEO / "geometry_c_v2_tokens_flops_time_best_target_clean.png")
    print(EFF / "A_data_scale_token_efficiency_ratio_clean.png")
    print(GEO / "geometry_c_v2_token_efficiency_ratio_best_target_clean.png")
    print(GEO / "geometry_c_v2_tokens_flops_time_best_target_clean.png")


if __name__ == "__main__":
    main()
