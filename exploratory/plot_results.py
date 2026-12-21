"""Draw success-cost curves from the exported per-budget summary."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from experiment import METHODS, ROOT

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    with (args.results / "harness_summary.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    colors = ("#4d5864", "#bc5d25", "#7a61ae", "#668fa8", "#00736f")
    markers = ("s", "^", "D", "x", "o")
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.25), sharey=True)
    for ax, split, title in zip(axes, ("test", "shift"), ("In distribution", "Distribution shift")):
        for method, color, marker in zip(METHODS, colors, markers):
            data = sorted((r for r in rows if r["split"] == split and r["method"] == method),
                          key=lambda r: int(r["budget"]))
            ax.plot([float(r["cost"]) for r in data], [float(r["success"]) for r in data],
                    label=method, color=color, marker=marker,
                    lw=2.3 if method == "Adaptive" else 1.2, ms=5)
        ax.set(title=title, xlabel="Mean execution cost (units)", xlim=(2, 28), ylim=(0, 1.04))
        ax.set_xticks((5, 10, 15, 20, 25))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.26)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Workflow success rate")
    lines, labels = axes[0].get_legend_handles_labels()
    fig.legend(lines, labels, loc="lower center", ncol=5, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 0.008))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.26, top=0.86, wspace=0.15)
    fig.savefig(args.results / "success_cost.png", dpi=300, facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    main()
