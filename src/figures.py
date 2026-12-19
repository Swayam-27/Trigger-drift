"""Plots. Every plot is drawn from results/results.csv and nothing else."""

import matplotlib.pyplot as plt

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"


def plot_accuracy_vs_bits(results, out_path=None):
    """Clean test accuracy against bit width: mean and spread over seeds."""
    clean = results[(results["drift_kind"] == "none") & (results["backend"] == "keras")]
    quant = clean[clean["model_kind"] == "quant"]
    stats = quant.groupby("bits")["accuracy"].agg(["mean", "std", "count"]).sort_index()
    baseline = clean[clean["model_kind"] == "float"]["accuracy"].mean()

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    x = range(len(stats))  # even spacing, so 2, 3 and 4 bits are not squashed
    ax.axhline(baseline, color=MUTED, lw=1, ls="--")
    ax.annotate(f"Float model: {baseline:.3f}", (0, baseline), xytext=(0, 5),
                textcoords="offset points", color=MUTED, fontsize=9)
    ax.errorbar(x, stats["mean"], yerr=stats["std"].fillna(0), color=BLUE,
                lw=2, marker="o", ms=8, capsize=4, elinewidth=1.5)
    ax.axhline(0.2, color=MUTED, lw=1, ls=":")
    ax.annotate("Random guessing: about 0.2", (len(stats) - 1, 0.2), xytext=(0, 5),
                textcoords="offset points", ha="right", color=MUTED, fontsize=9)
    ax.set_xticks(list(x), [str(int(b)) for b in stats.index])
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
