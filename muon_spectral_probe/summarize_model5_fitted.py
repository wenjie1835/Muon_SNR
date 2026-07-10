from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("muon_spectral_probe")
OUT = ROOT / "results_extended_summary_v1" / "model5_fitted_v1"
OUT.mkdir(parents=True, exist_ok=True)
DIRS = [ROOT / "results_model5_fitted_v1_small", ROOT / "results_model5_fitted_v1_large"]
ORDER = ["xsmall", "small1", "small2", "medium1", "medium2"]
BLOCK = 128


def load_all():
    logs = []
    selected = []
    for d in DIRS:
        logs.append(pd.read_csv(d / "model5_fitted_logs.csv"))
        selected.append(pd.read_csv(d / "model5_fitted_selected.csv"))
    logs = pd.concat(logs, ignore_index=True)
    selected = pd.concat(selected, ignore_index=True)
    for df in [logs, selected]:
        df["model_size"] = pd.Categorical(df["model_size"], categories=ORDER, ordered=True)
    logs["tokens_seen"] = logs["step"] * logs["batch_size"] * BLOCK
    logs["approx_train_flops_6N"] = 6.0 * logs["n_params"] * logs["tokens_seen"]
    selected["approx_train_flops_selected_6N"] = 6.0 * selected["n_params"] * selected["tokens_seen_selected"]
    return logs, selected


def first_reach(curve, target):
    g = curve.sort_values("step")
    prev = None
    for _, row in g.iterrows():
        if row["val_loss"] <= target:
            if prev is None or prev["val_loss"] <= target:
                return True, float(row["tokens_seen"]), float(row["approx_train_flops_6N"]), float(row["seconds"])
            denom = prev["val_loss"] - row["val_loss"]
            frac = 0.0 if abs(denom) < 1e-12 else (prev["val_loss"] - target) / denom
            frac = float(np.clip(frac, 0, 1))
            return (
                True,
                float(prev["tokens_seen"] + frac * (row["tokens_seen"] - prev["tokens_seen"])),
                float(prev["approx_train_flops_6N"] + frac * (row["approx_train_flops_6N"] - prev["approx_train_flops_6N"])),
                float(prev["seconds"] + frac * (row["seconds"] - prev["seconds"])),
            )
        prev = row
    last = g.sort_values("step").tail(1).iloc[0]
    return False, float(last["tokens_seen"]), float(last["approx_train_flops_6N"]), float(last["seconds"])


def derive_efficiency(logs, selected):
    rows = []
    adam_targets = selected[selected.optimizer == "adamw"][
        ["model_size", "seed", "selected_val_loss"]
    ].rename(columns={"selected_val_loss": "target_loss"})
    for _, target_row in adam_targets.iterrows():
        model = target_row["model_size"]
        seed = int(target_row["seed"])
        target = float(target_row["target_loss"])
        rec = {"model_size": model, "seed": seed, "target_loss": target}
        for opt in ["adamw", "muon"]:
            curve = logs[(logs.model_size == model) & (logs.seed == seed) & (logs.optimizer == opt)]
            reached, tok, flops, seconds = first_reach(curve, target)
            rec[f"{opt}_reached"] = reached
            rec[f"{opt}_tokens"] = tok
            rec[f"{opt}_flops"] = flops
            rec[f"{opt}_seconds"] = seconds
        if rec["muon_reached"] and rec["muon_tokens"] > 0:
            rec["token_efficiency_ratio"] = rec["adamw_tokens"] / rec["muon_tokens"]
            rec["flops_efficiency_ratio"] = rec["adamw_flops"] / rec["muon_flops"]
            rec["time_efficiency_ratio"] = rec["adamw_seconds"] / rec["muon_seconds"]
            rec["status"] = "exact"
        else:
            rec["token_efficiency_ratio"] = np.nan
            rec["flops_efficiency_ratio"] = np.nan
            rec["time_efficiency_ratio"] = np.nan
            rec["status"] = "muon_not_reached"
        rows.append(rec)
    eff = pd.DataFrame(rows)
    eff["model_size"] = pd.Categorical(eff["model_size"], categories=ORDER, ordered=True)
    eff = eff.sort_values(["model_size", "seed"])
    eff.to_csv(OUT / "model5_fitted_efficiency_by_seed.csv", index=False)
    agg = eff.groupby("model_size", observed=False).agg(
        n=("seed", "size"),
        exact_n=("status", lambda s: int((s == "exact").sum())),
        target_loss=("target_loss", "mean"),
        adamw_tokens=("adamw_tokens", "mean"),
        muon_tokens=("muon_tokens", "mean"),
        adamw_flops=("adamw_flops", "mean"),
        muon_flops=("muon_flops", "mean"),
        adamw_seconds=("adamw_seconds", "mean"),
        muon_seconds=("muon_seconds", "mean"),
        token_efficiency_ratio=("token_efficiency_ratio", "mean"),
        token_efficiency_sem=("token_efficiency_ratio", "sem"),
        flops_efficiency_ratio=("flops_efficiency_ratio", "mean"),
        time_efficiency_ratio=("time_efficiency_ratio", "mean"),
    ).reset_index()
    agg.to_csv(OUT / "model5_fitted_efficiency_aggregate.csv", index=False)
    return eff, agg


def selected_summary(selected):
    agg = selected.groupby(["model_size", "optimizer"], observed=False).agg(
        n_params=("n_params", "mean"),
        selected_step=("selected_step", "mean"),
        actual_stop_step=("actual_stop_step", "mean"),
        selected_val_loss=("selected_val_loss", "mean"),
        final_logged_val_loss=("final_logged_val_loss", "mean"),
        final_minus_selected=("final_minus_selected", "mean"),
        tokens_seen_selected=("tokens_seen_selected", "mean"),
        trained_tokens_per_param_selected=("trained_tokens_per_param_selected", "mean"),
    ).reset_index()
    agg.to_csv(OUT / "model5_fitted_selected_aggregate.csv", index=False)
    return agg


def plot_results(sel_agg, eff_agg):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    x = np.arange(len(ORDER))
    for opt, color, marker in [("adamw", "#4C78A8", "o"), ("muon", "#F58518", "s")]:
        g = sel_agg[sel_agg.optimizer == opt].set_index("model_size").reindex(ORDER)
        axes[0].plot(x, g["selected_val_loss"].astype(float), marker=marker, color=color, lw=2.2, label=opt)
    axes[0].set_title("Fitted-state validation loss")
    axes[0].set_ylabel("Selected validation loss")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ORDER, rotation=20)
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    e = eff_agg.set_index("model_size").reindex(ORDER)
    y = e["token_efficiency_ratio"].astype(float).values
    axes[1].bar(x, y, color="#4C78A8", alpha=0.88)
    err = e["token_efficiency_sem"].astype(float).values
    for i, (yy, ee) in enumerate(zip(y, err)):
        if np.isfinite(yy):
            axes[1].text(i, yy, f"{yy:.2f}", ha="center", va="bottom", fontsize=9)
        if np.isfinite(yy) and np.isfinite(ee):
            axes[1].errorbar(i, yy, yerr=ee, color="black", capsize=3, lw=1)
    axes[1].axhline(1.0, color="black", lw=1)
    axes[1].set_title("Token efficiency ratio")
    axes[1].set_ylabel("AdamW tokens / Muon tokens")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ORDER, rotation=20)
    axes[1].grid(True, axis="y", alpha=0.25)

    for opt, color, marker in [("adamw", "#4C78A8", "o"), ("muon", "#F58518", "s")]:
        g = sel_agg[sel_agg.optimizer == opt].set_index("model_size").reindex(ORDER)
        axes[2].plot(x, g["final_minus_selected"].astype(float), marker=marker, color=color, lw=2.2, label=opt)
    axes[2].axhline(0, color="black", lw=1)
    axes[2].set_title("Actual stop - selected loss")
    axes[2].set_ylabel("Validation loss gap")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(ORDER, rotation=20)
    axes[2].grid(True, alpha=0.25)
    axes[2].legend()

    fig.suptitle("Experiment B retrained with LR decay + early stopping", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT / "model5_fitted_main_results.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    metrics = [
        ("adamw_tokens", "muon_tokens", "Tokens to AdamW fitted target"),
        ("adamw_flops", "muon_flops", "Approx FLOPs to target"),
        ("adamw_seconds", "muon_seconds", "Seconds to target"),
    ]
    width = 0.36
    for ax, (a_col, m_col, title) in zip(axes, metrics):
        ax.bar(x - width / 2, e[a_col].astype(float), width=width, color="#4C78A8", alpha=0.88, label="AdamW")
        ax.bar(x + width / 2, e[m_col].astype(float), width=width, color="#F58518", alpha=0.88, label="Muon")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(ORDER, rotation=20)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Experiment B fitted-state cost to target", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT / "model5_fitted_tokens_flops_time.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    logs, selected = load_all()
    logs.to_csv(OUT / "model5_fitted_logs_combined.csv", index=False)
    selected.to_csv(OUT / "model5_fitted_selected_combined.csv", index=False)
    sel_agg = selected_summary(selected)
    _, eff_agg = derive_efficiency(logs, selected)
    plot_results(sel_agg, eff_agg)
    print("WROTE", OUT.resolve())
    print("\nSELECTED")
    print(sel_agg.to_string(index=False))
    print("\nEFFICIENCY")
    print(eff_agg.to_string(index=False))


if __name__ == "__main__":
    main()
