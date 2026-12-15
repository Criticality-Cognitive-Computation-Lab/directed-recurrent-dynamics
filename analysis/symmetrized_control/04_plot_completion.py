#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
import seaborn as sns


INTACT_COLOR = "#F2A900"
SYMMETRIZED_COLOR = "#0072B2"
REVERSED_COLOR = "#6F42C1"
CONDITION_COLORS = [INTACT_COLOR, SYMMETRIZED_COLOR, REVERSED_COLOR]


def holm_adjust(pvalues):
    """Holm family-wise error correction without an extra dependency."""
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    adjusted = np.empty_like(pvalues)
    running = 0.0
    m = len(pvalues)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvalues[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def format_p(pvalue):
    if pvalue < 0.001:
        return r"$p_{\mathrm{Holm}} < 0.001$"
    return rf"$p_{{\mathrm{{Holm}}}} = {pvalue:.3f}$"


def add_bracket(ax, x1, x2, y, height, text):
    ax.plot([x1, x1, x2, x2], [y, y + height, y + height, y],
            color="black", lw=.7, clip_on=False)
    ax.text((x1 + x2) / 2, y + height, text, ha="center", va="bottom",
            fontsize=6.5, clip_on=False)


def draw_reciprocal_state(ax, center_x, title, color, widths, operation):
    """Draw one reciprocal E--E pair; line width encodes the two weights."""
    left = (center_x - 0.34, 0.53)
    right = (center_x + 0.34, 0.53)
    ax.add_patch(FancyBboxPatch(
        (center_x - 0.56, 0.17), 1.12, 0.69,
        boxstyle="round,pad=0.02,rounding_size=0.035",
        facecolor="white", edgecolor="0.82", linewidth=0.9, zorder=0,
    ))
    for start, end, width, rad in (
        (left, right, widths[0], 0.27),
        (right, left, widths[1], 0.27),
    ):
        ax.add_patch(FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=12,
            connectionstyle=f"arc3,rad={rad}", linewidth=width,
            color=color, shrinkA=15, shrinkB=15, zorder=2,
        ))
    for xy, label in ((left, r"$E_i$"), (right, r"$E_j$")):
        ax.add_patch(Circle(
            xy, 0.075, facecolor="#333333", edgecolor="white",
            linewidth=1.2, zorder=4,
        ))
        ax.text(*xy, label, color="white", ha="center", va="center",
                fontsize=8.4, fontweight="bold", zorder=5)
    ax.text(center_x, 0.78, title, ha="center", va="center",
            fontsize=10.5, fontweight="semibold")
    ax.text(center_x, 0.235, operation, ha="center", va="center",
            fontsize=9.2, color="0.22")


def draw_symmetry_schematic(ax):
    ax.set_xlim(0, 4.8)
    ax.set_ylim(0.08, 1.08)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title("A  Reciprocal E–E weight interventions",
                 loc="left", fontweight="bold", pad=1)

    draw_reciprocal_state(
        ax, 0.72, "Intact", INTACT_COLOR, (4.4, 1.4),
        r"$W_{ij}\ne W_{ji}$",
    )
    draw_reciprocal_state(
        ax, 2.40, "Symmetrized", SYMMETRIZED_COLOR, (2.9, 2.9),
        r"$W_{ij}=W_{ji}=(W_{ij}^{0}+W_{ji}^{0})/2$",
    )
    draw_reciprocal_state(
        ax, 4.08, "Reversed", REVERSED_COLOR, (1.4, 4.4),
        r"$W_{ij}=W_{ji}^{0},\quad W_{ji}=W_{ij}^{0}$",
    )
    for x, label in ((1.56, "Average"), (3.24, "Swap")):
        ax.add_patch(FancyArrowPatch(
            (x - 0.14, 0.53), (x + 0.14, 0.53),
            arrowstyle="-|>", mutation_scale=16, linewidth=1.8,
            color="#222222", zorder=6,
        ))
        ax.text(x, 0.63, label, ha="center", va="bottom",
                fontsize=9.2, fontweight="bold")
    ax.text(2.08, 0.955, r"$E_i$: Earlier", ha="right", va="center", fontsize=8.5)
    ax.text(2.72, 0.955, r"$E_j$: Later", ha="left", va="center", fontsize=8.5)
    ax.add_patch(FancyArrowPatch(
        (2.16, 0.955), (2.64, 0.955), arrowstyle="-|>",
        mutation_scale=13, linewidth=1.1, color="0.35",
    ))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--analysis-dir",
                   default=str(Path(__file__).resolve().parents[2] / "results" / "symmetrized_control"))
    args = p.parse_args()
    out = Path(args.analysis_dir)
    df = pd.read_csv(out / "completion_by_seed.csv")
    stats = pd.read_csv(out / "completion_pairwise_stats.csv")
    order = ["Trajectory_trained", "Trajectory_symmetrized", "Trajectory_reversed"]
    metrics = [
        ("cue_off_direction_tau", "Position tracking (Kendall tau)"),
        ("cue_off_path_minus_offpath", "Hidden path - off-path activity"),
        ("cue_off_trajectory_selectivity", "Trajectory selectivity"),
    ]
    displayed = stats[
        stats["metric"].isin([metric for metric, _ in metrics])
        & stats["condition_b"].isin(order[1:])
    ].copy()
    displayed["p_holm"] = holm_adjust(displayed["p_signflip_greater"])
    displayed.to_csv(out / "completion_plotted_stats.csv", index=False)

    sns.set_theme(style="ticks", context="paper")
    fig = plt.figure(figsize=(9.2, 5.75), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=[0.72, 1.45])
    ax_a = fig.add_subplot(grid[0, :])
    axes = [fig.add_subplot(grid[1, i]) for i in range(3)]
    draw_symmetry_schematic(ax_a)
    for ax, (metric, label) in zip(axes, metrics):
        pivot = df.pivot(index="training_seed", columns="condition", values=metric)
        available = [x for x in order if x in pivot]
        paired = pivot[available].dropna()
        for _, row in paired.iterrows():
            ax.plot(range(len(available)), row.values, color="0.75", lw=.6, alpha=.55)
        for x, condition in enumerate(available):
            vals = paired[condition]
            ax.scatter([x] * len(vals), vals, s=9,
                       color=CONDITION_COLORS[order.index(condition)],
                       alpha=.7, zorder=3)
            ax.scatter(x, vals.median(), marker="D", s=38, facecolor="white",
                       edgecolor="black", zorder=4)
        ax.axhline(0, color="0.25", lw=.6, ls="--")
        ax.set_xticks(range(len(available)), ["Intact", "Sym.", "Reversed"])
        ax.set_ylabel(label)

        ymin = float(np.nanmin(paired.to_numpy()))
        ymax = float(np.nanmax(paired.to_numpy()))
        span = max(ymax - ymin, 0.1)
        bracket_height = 0.035 * span
        base = ymax + 0.09 * span
        for level, condition in enumerate(order[1:]):
            row = displayed[
                (displayed["metric"] == metric)
                & (displayed["condition_b"] == condition)
            ]
            if row.empty or condition not in available:
                continue
            x2 = available.index(condition)
            add_bracket(
                ax, 0, x2, base + level * 0.17 * span, bracket_height,
                format_p(float(row.iloc[0]["p_holm"])),
            )
        ax.set_ylim(top=base + 0.35 * span)
        sns.despine(ax=ax)
    for ax, panel, title in zip(
        axes,
        ("B", "C", "D"),
        ("Position tracking", "Path-specific activity", "Trajectory selectivity"),
    ):
        ax.set_title(f"{panel}  {title}", loc="left", fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figS_symmetrized_control.{ext}", dpi=300, bbox_inches="tight")
    print(f"[DONE] {out / 'figS_symmetrized_control.pdf'}")


if __name__ == "__main__":
    main()
