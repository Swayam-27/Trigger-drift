"""Plots. Every result plot is drawn from results/results.csv and nothing else.

The one exception is plot_feature_shift, which shows the input data itself.
"""

import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"


def plot_accuracy_vs_bits(results, out_path=None):
    """Clean test accuracy against bit width: mean and spread over seeds."""
    clean = results[(results["drift_kind"] == "none") & (results["backend"] == "keras")]
    quant = clean[clean["model_kind"].isin(["quant", "quant_learned"])]
    stats = quant.groupby(["model_kind", "bits"])["accuracy"].agg(["mean", "std", "count"])
    bits = sorted(quant["bits"].unique())
    baseline = clean[clean["model_kind"] == "float"]["accuracy"].mean()

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    x = {b: i for i, b in enumerate(bits)}  # even spacing, so low bits are not squashed
    ax.axhline(baseline, color=MUTED, lw=1, ls="--")
    ax.annotate(f"Float model: {baseline:.3f}", (0, baseline), xytext=(0, 5),
                textcoords="offset points", color=MUTED, fontsize=9)
    for kind, label, color, marker in (
            ("quant", "Range covers the maximum", BLUE, "o"),
            ("quant_learned", "Learned range, outliers clamped", ORANGE, "s")):
        if kind not in stats.index.get_level_values("model_kind"):
            continue
        s = stats.loc[kind]
        ax.errorbar([x[b] for b in s.index], s["mean"], yerr=s["std"].fillna(0),
                    color=color, lw=2, marker=marker, ms=7, capsize=4,
                    elinewidth=1.5, label=label)
    ax.legend(loc="center right", frameon=False, labelcolor=MUTED, fontsize=9)
    ax.axhline(0.2, color=MUTED, lw=1, ls=":")
    ax.annotate("Random guessing: about 0.2", (len(bits) - 1, 0.2), xytext=(0, 5),
                textcoords="offset points", ha="right", color=MUTED, fontsize=9)
    ax.set_xticks(list(x.values()), [str(int(b)) for b in bits])
    ax.set_xlabel("Bits per number", color=INK)
    ax.set_ylabel("Test accuracy", color=INK)
    ax.set_ylim(0.1, 0.85)
    n = stats["count"]
    seeds = f"{n.min()}" if n.min() == n.max() else f"{n.min()}-{n.max()}"
    ax.set_title(f"Clean accuracy by bit width (mean ± std, {seeds} seeds)",
                 loc="left", color=INK, fontsize=11)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path)
    return fig, stats


def plot_feature_shift(X_before, X_after, columns, title, out_path=None, ncols=4):
    """Histogram of each feature before (filled) and after (line) a drift."""
    ncols = min(ncols, len(columns))
    nrows = -(-len(columns) // ncols)
    width = max(3 * ncols, 6)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, 2.2 * nrows + 1),
                             dpi=130, squeeze=False)
    for ax in axes.flat[len(columns):]:
        ax.set_visible(False)
    for ax, col in zip(axes.flat, columns):
        before, after = X_before[col].to_numpy(), X_after[col].to_numpy()
        # Same bins for both. The outer 0.1% on each side is cut from view only.
        low, high = np.percentile(np.concatenate([before, after]), [0.1, 99.9])
        if np.all(before == np.round(before)):   # whole numbers: one bin per value
            bins = np.arange(np.floor(low), np.ceil(high) + 2) - 0.5
        else:
            bins = np.linspace(low, high, 60)
        ax.hist(before, bins=bins, color=BLUE, alpha=0.35, label="Before")
        ax.hist(after, bins=bins, color=ORANGE, histtype="step", lw=1.5, label="After")
        ax.set_title(col, loc="left", color=INK, fontsize=9)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(colors=MUTED, length=0, labelsize=8)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    fig.legend(handles, labels, loc="upper right", ncols=2, frameon=False,
               labelcolor=MUTED, fontsize=9)
    fig.supylabel("Number of jets", color=INK, fontsize=9)
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path)
    return fig
