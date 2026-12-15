#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np
import pandas as pd


INTACT_COLOR = "#F2A900"
SILENCED_COLOR = "#8E24AA"
CONDITION_COLORS = [INTACT_COLOR, SILENCED_COLOR]


def bootstrap_interval(values: np.ndarray, *, seed: int):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(values), size=(10000, len(values)))
    boot = np.median(values[index], axis=1)
    return float(np.median(values)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def p_label(p: float) -> str:
    if not np.isfinite(p):
        return "n.s."
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def add_significance(ax, p: float) -> None:
    ymin, ymax = ax.get_ylim()
    span = max(ymax - ymin, 1e-9)
    y = ymax + 0.06 * span
    h = 0.025 * span
    ax.plot([0, 0, 1, 1], [y, y + h, y + h, y], color="black", linewidth=1.1, clip_on=False)
    label = p_label(p)
    if np.isfinite(p) and p < 1e-4:
        ptext = r"$p<10^{-4}$"
    elif np.isfinite(p):
        ptext = rf"$p={p:.3g}$"
    else:
        ptext = ""
    text = label if label == "n.s." else f"{label}\n{ptext}"
    ax.text(0.5, y + h + 0.012 * span, text, ha="center", va="bottom", fontsize=9, linespacing=0.9)
    ax.set_ylim(ymin, ymax + 0.18 * span)


def paired_panel(ax, frame, metric, conditions, ylabel, title, seed, p_value=None):
    pivot = frame.pivot(index="training_seed", columns="condition", values=metric)
    pivot = pivot[conditions].dropna()
    for _, row in pivot.iterrows():
        ax.plot([0, 1], row.values, color="0.76", linewidth=0.75, alpha=0.42, zorder=1)
    for index, condition in enumerate(conditions):
        values = pivot[condition].to_numpy(float)
        jitter = np.linspace(-0.045, 0.045, len(values)) if len(values) else np.asarray([])
        color = CONDITION_COLORS[index]
        ax.scatter(
            np.full(len(values), index) + jitter,
            values,
            s=25,
            color=color,
            edgecolor="white",
            linewidth=0.35,
            alpha=0.68,
            zorder=2,
        )
        median, low, high = bootstrap_interval(values, seed=seed + index)
        ax.errorbar(
            index,
            median,
            yerr=[[median - low], [high - median]],
            fmt="D",
            markersize=6.5,
            color="black",
            ecolor="black",
            markerfacecolor=color,
            markeredgecolor="black",
            markeredgewidth=0.8,
            capsize=3,
            zorder=4,
        )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Intact", "E→E Silenced"])
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="center", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    if p_value is not None:
        add_significance(ax, float(p_value))


def matched_rate_panel(ax, qc: pd.DataFrame, title: str = "B  Matched firing rate") -> None:
    """Plot silenced versus intact firing rates for the three QC measurements."""
    specs = [
        ("cue_on_e_rate", "Cue-on E", "o", "#555555"),
        ("cue_off_e_rate", "Cue-off E", "s", "#D1495B"),
        ("cue_off_i_rate", "Cue-off I", "^", "#4C78A8"),
    ]
    all_values = []
    for metric, label, marker, color in specs:
        intact = qc[f"intact_{metric}"].to_numpy(float)
        silenced = qc[f"silenced_{metric}"].to_numpy(float)
        valid = np.isfinite(intact) & np.isfinite(silenced)
        intact = intact[valid]
        silenced = silenced[valid]
        all_values.extend((intact, silenced))
        ax.scatter(
            intact,
            silenced,
            marker=marker,
            s=31,
            color=color,
            edgecolor="white",
            linewidth=0.45,
            alpha=0.72,
            label=label,
            zorder=3,
        )
    finite = np.concatenate(all_values)
    finite = finite[np.isfinite(finite)]
    lower = float(np.min(finite)) if finite.size else 0.0
    upper = float(np.max(finite)) if finite.size else 1.0
    padding = max(0.06 * (upper - lower), 0.05)
    lower = max(0.0, lower - padding)
    upper += padding
    ax.plot([lower, upper], [lower, upper], color="black", linestyle="--", linewidth=1.15, zorder=1)
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Intact firing rate (Hz)")
    ax.set_ylabel("E→E Silenced firing rate (Hz)")
    ax.set_title(title, loc="center", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.2, loc="upper left", handletextpad=0.4)
    ax.spines[["top", "right"]].set_visible(False)


def _node(ax, xy, label, color, *, radius=0.050):
    ax.add_patch(Circle(xy, radius, facecolor=color, edgecolor="white", linewidth=1.2, zorder=5))
    ax.text(*xy, label, color="white", ha="center", va="center", fontsize=9,
            fontweight="bold", zorder=6)


def _synapse(ax, start, end, color, *, linewidth=2.0, linestyle="-"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=linewidth,
            linestyle=linestyle,
            color=color,
            shrinkA=12,
            shrinkB=12,
            zorder=2,
        )
    )


def draw_silencing_schematic(ax) -> None:
    ax.set_xlim(0.22, 1.32)
    ax.set_ylim(0.18, 0.88)
    ax.set_aspect("equal")
    ax.set_anchor((0.5, 0.28))
    ax.axis("off")
    ax.set_title("A  Experimental Protocol", loc="center", fontweight="bold")

    left_e = (0.30, 0.50)
    left_targets = [(0.53, 0.66), (0.53, 0.50)]
    left_i = (0.53, 0.34)
    _node(ax, left_e, "E", "#333333")
    for target in left_targets:
        _synapse(ax, left_e, target, "#D1495B", linewidth=3.0)
        _node(ax, target, "E", "#D1495B", radius=0.042)
    _synapse(ax, left_e, left_i, "#4C78A8", linewidth=2.2)
    _node(ax, left_i, "I", "#4C78A8", radius=0.042)
    ax.text(0.42, 0.81, "Intact", ha="center", va="center", fontsize=10.5, fontweight="semibold")

    right_e = (0.86, 0.50)
    right_targets = [(1.09, 0.66), (1.09, 0.50)]
    right_i = (1.09, 0.34)
    _node(ax, right_e, "E", "#333333")
    for target in right_targets:
        _synapse(ax, right_e, target, "0.65", linewidth=1.6, linestyle="--")
        _node(ax, target, "E", "#D1495B", radius=0.042)
        midpoint = ((right_e[0] + target[0]) / 2, (right_e[1] + target[1]) / 2)
        ax.text(*midpoint, "×", color=SILENCED_COLOR, fontsize=18, fontweight="bold",
                ha="center", va="center", zorder=8)
    _synapse(ax, right_e, right_i, "#4C78A8", linewidth=2.2)
    _node(ax, right_i, "I", "#4C78A8", radius=0.042)
    ax.text(0.98, 0.81, "E→E synapses silenced", color="black",
            ha="center", va="center", fontsize=10.5, fontweight="semibold")

    ax.add_patch(
        FancyArrowPatch((0.66, 0.50), (0.77, 0.50), arrowstyle="-|>", mutation_scale=16,
                        linewidth=2.0, color="#222222", zorder=8)
    )
    ax.text(0.715, 0.56, "Cue off", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # Independent positive stochastic current is added to both populations at every step.
    for target, label_y, label in (
        (right_targets[1], 0.43, "E(t)"),
        (right_i, 0.27, "I(t)"),
    ):
        start = (1.27, target[1])
        _synapse(ax, start, target, SILENCED_COLOR, linewidth=2.0)
        ax.text(1.29, label_y, label, color=SILENCED_COLOR, ha="right", va="center",
                fontsize=8.4, fontweight="bold")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-dir", default=str(Path(__file__).resolve().parents[2] / "results/post_offset_silencing_v3"))
    parser.add_argument(
        "--conditions",
        default="Trajectory_trained_postoffset_intact_v3,Trajectory_trained_postoffset_silenced_v3",
    )
    args = parser.parse_args()

    out = Path(args.analysis_dir)
    conditions = [x.strip() for x in args.conditions.split(",") if x.strip()]
    completion = pd.read_csv(out / "silencing_completion_by_seed.csv")
    qc = pd.read_csv(out / "rate_match_qc_by_seed.csv")
    stats = pd.read_csv(out / "silencing_completion_stats.csv")

    included = set(completion["training_seed"].astype(int).unique())
    qc = qc[qc["training_seed"].astype(int).isin(included)].copy()
    pmap = stats.set_index("metric")["p_signflip_greater"].to_dict()

    fig = plt.figure(figsize=(13.2, 4.4), constrained_layout=True)
    grid = fig.add_gridspec(1, 4, width_ratios=[2.05, 1.12, 0.78, 0.78])
    axes = [fig.add_subplot(grid[0, index]) for index in range(4)]
    draw_silencing_schematic(axes[0])
    matched_rate_panel(axes[1], qc)
    paired_panel(
        axes[2], completion, "cue_off_position_tracking_tau", conditions,
        "Position-tracking Kendall $\\tau$", "C  Forward Tracking", 9,
        pmap.get("cue_off_position_tracking_tau"),
    )
    paired_panel(
        axes[3], completion, "cue_off_forward_minus_reverse", conditions,
        "Forward − reverse evidence", "D  Direction Specificity", 11,
        pmap.get("cue_off_forward_minus_reverse"),
    )

    fig.savefig(out / "figS_recurrent_control.pdf", bbox_inches="tight")
    fig.savefig(out / "figS_recurrent_control.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] {out / 'figS_recurrent_control.pdf'}", flush=True)


if __name__ == "__main__":
    main()
