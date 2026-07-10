
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("results_8k")
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

df = pd.read_csv(OUT / "metrics.csv")
with open(OUT / "top_eigenvalues.json") as f:
    eigs = json.load(f)

palette = {
    "wikipedia": "#2f6f9f",
    "c4": "#c6533c",
    "pile_uncopyrighted": "#4f8f5b",
}
labels = {
    "wikipedia": "Wikipedia",
    "c4": "C4",
    "pile_uncopyrighted": "Pile uncopyrighted",
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.8,
})

fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.34, wspace=0.28)

ax1 = fig.add_subplot(gs[0, 0])
for dataset, g in df.groupby("dataset"):
    g = g.sort_values("sample_size")
    ax1.plot(g.sample_size, g.top10_ratio, marker="o", color=palette[dataset], label=labels[dataset], linewidth=2)
ax1.set_xscale("log", base=2)
ax1.set_title("Top-10 Variance Share")
ax1.set_xlabel("Sample size (chunks)")
ax1.set_ylabel("Explained variance")
ax1.legend(frameon=False)

ax2 = fig.add_subplot(gs[0, 1])
for dataset, g in df.groupby("dataset"):
    g = g.sort_values("sample_size")
    ax2.plot(g.sample_size, g.top50_ratio, marker="o", color=palette[dataset], label=labels[dataset], linewidth=2)
ax2.set_xscale("log", base=2)
ax2.set_title("Top-50 Variance Share")
ax2.set_xlabel("Sample size (chunks)")
ax2.set_ylabel("Explained variance")

ax3 = fig.add_subplot(gs[0, 2])
for dataset, g in df.groupby("dataset"):
    g = g.sort_values("sample_size")
    tail = 1 - g.topk_ratio
    ax3.plot(g.sample_size, tail, marker="o", color=palette[dataset], label=labels[dataset], linewidth=2)
ax3.set_xscale("log", base=2)
ax3.set_title("Variance Outside Top-64")
ax3.set_xlabel("Sample size (chunks)")
ax3.set_ylabel("Tail variance mass")

ax4 = fig.add_subplot(gs[1, 0])
summary = []
for dataset, g in df.groupby("dataset"):
    a = g[g.sample_size == 1000].iloc[0]
    b = g[g.sample_size == 8000].iloc[0]
    summary.append((dataset, (b.top10_ratio / a.top10_ratio - 1) * 100, (b.top50_ratio / a.top50_ratio - 1) * 100, (b.topk_ratio / a.topk_ratio - 1) * 100))
summary_df = pd.DataFrame(summary, columns=["dataset", "top10", "top50", "top64"])
x = np.arange(len(summary_df))
w = 0.24
ax4.bar(x - w, summary_df.top10, width=w, color="#8bb6d6", label="Top-10")
ax4.bar(x, summary_df.top50, width=w, color="#d98b73", label="Top-50")
ax4.bar(x + w, summary_df.top64, width=w, color="#8fbe93", label="Top-64")
ax4.axhline(0, color="#333333", linewidth=1)
ax4.set_xticks(x)
ax4.set_xticklabels([labels[d] for d in summary_df.dataset], rotation=18, ha="right")
ax4.set_title("Change From 1000 to 8000 Chunks")
ax4.set_ylabel("Relative change (%)")
ax4.legend(frameon=False)

ax5 = fig.add_subplot(gs[1, 1])
for dataset, g in df.groupby("dataset"):
    g = g.sort_values("sample_size")
    ax5.plot(g.sample_size, g.power_law_slope_topk, marker="o", color=palette[dataset], label=labels[dataset], linewidth=2)
ax5.set_xscale("log", base=2)
ax5.set_title("Top-64 Log-Log Spectral Slope")
ax5.set_xlabel("Sample size (chunks)")
ax5.set_ylabel("Slope")

ax6 = fig.add_subplot(gs[1, 2])
latest = df[df.sample_size == 8000].copy().sort_values("dataset")
ax6.bar([labels[d] for d in latest.dataset], latest.top1_ratio, color=[palette[d] for d in latest.dataset])
ax6.set_title("Top-1 Variance Share at 8000 Chunks")
ax6.set_ylabel("Explained variance")
ax6.tick_params(axis="x", rotation=18)

fig.suptitle("Raw Text Isotropy Probe: Principal-Direction Dominance Falls With Sample Size", fontsize=16, y=0.98)
fig.text(0.5, 0.018, "Fixed non-trained word unigram+bigram hash features; centered sparse SVD; 32,768 dimensions; top-k ratios divide by total centered variance.", ha="center", fontsize=9, color="#555555")
fig.savefig(FIG / "isotropy_dashboard.png", dpi=200, bbox_inches="tight")
fig.savefig(FIG / "isotropy_dashboard.pdf", bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True)
for ax, dataset in zip(axes, ["wikipedia", "c4", "pile_uncopyrighted"]):
    for n, color in [(1000, "#9ecae1"), (2000, "#6baed6"), (4000, "#3182bd"), (8000, "#08519c")]:
        vals = np.array(eigs[f"{dataset}_{n}"], dtype=float)
        vals = vals / vals.sum()
        ax.plot(np.arange(1, len(vals) + 1), vals, label=str(n), color=color, linewidth=2)
    ax.set_yscale("log")
    ax.set_title(labels[dataset])
    ax.set_xlabel("Eigenvalue rank within top 64")
    ax.grid(True, which="both", alpha=0.25)
axes[0].set_ylabel("Normalized top-64 eigenvalue mass (log)")
axes[-1].legend(title="chunks", frameon=False)
fig.suptitle("Top-64 Eigenvalue Spectra", fontsize=15)
fig.savefig(FIG / "eigen_spectra_top64.png", dpi=200, bbox_inches="tight")
fig.savefig(FIG / "eigen_spectra_top64.pdf", bbox_inches="tight")
plt.close(fig)

table = pd.read_csv(OUT / "summary_changes.csv")
table["dataset"] = table["dataset"].map(labels)
show = table[["dataset", "top10_delta_pct", "top50_delta_pct", "top64_delta_pct", "tail_after_top64_1000", "tail_after_top64_8000"]].copy()
show.columns = ["Dataset", "Top-10 change", "Top-50 change", "Top-64 change", "Tail@1k", "Tail@8k"]
for col in ["Top-10 change", "Top-50 change", "Top-64 change"]:
    show[col] = show[col].map(lambda v: f"{v:.2f}%")
for col in ["Tail@1k", "Tail@8k"]:
    show[col] = show[col].map(lambda v: f"{v:.2f}")
fig, ax = plt.subplots(figsize=(12, 2.8))
ax.axis("off")
tab = ax.table(cellText=show.values, colLabels=show.columns, cellLoc="center", loc="center")
tab.auto_set_font_size(False)
tab.set_fontsize(10.5)
tab.scale(1, 1.6)
for (r, c), cell in tab.get_celld().items():
    cell.set_edgecolor("#dddddd")
    if r == 0:
        cell.set_facecolor("#f0f3f5")
        cell.set_text_props(weight="bold")
    elif c == 0:
        cell.set_text_props(weight="bold")
fig.suptitle("Summary: Principal-Direction Dominance Decreases From 1000 to 8000 Chunks", fontsize=13, y=0.96)
fig.savefig(FIG / "summary_table.png", dpi=220, bbox_inches="tight")
fig.savefig(FIG / "summary_table.pdf", bbox_inches="tight")
plt.close(fig)

print("WROTE")
for path in sorted(FIG.iterdir()):
    print(path, path.stat().st_size)
