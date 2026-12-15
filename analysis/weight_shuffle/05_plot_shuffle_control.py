#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np
import pandas as pd


INTACT_COLOR = "#F2A900"
SHUFFLED_COLOR = "#556B2F"
CONDITION_COLORS = [INTACT_COLOR, SHUFFLED_COLOR]


def bootstrap(values, seed=0):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    med = np.median(x)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(10000, len(x)))
    lo, hi = np.percentile(np.median(x[idx], axis=1), [2.5, 97.5])
    return float(med), float(lo), float(hi)


def paired_signflip_p(values, *, seed=0, n_perm=100000):
    """Two-sided paired sign-flip test on the mean within-seed difference."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan
    observed = abs(float(np.mean(x)))
    rng = np.random.default_rng(seed)
    exceed = 0
    completed = 0
    batch_size = 5000
    while completed < n_perm:
        batch = min(batch_size, n_perm - completed)
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=(batch, len(x)))
        permuted = np.abs(np.mean(signs * x[None, :], axis=1))
        exceed += int(np.sum(permuted >= observed))
        completed += batch
    return float((exceed + 1) / (n_perm + 1))


def significance_text(p):
    if not np.isfinite(p):
        return "n.s."
    if p < 1e-4:
        return r"****  $p<10^{-4}$"
    if p < 1e-3:
        stars = "***"
    elif p < 1e-2:
        stars = "**"
    elif p < 0.05:
        stars = "*"
    else:
        stars = "n.s."
    return rf"{stars}  $p={p:.3g}$"


def add_significance(ax, p):
    ymin, ymax = ax.get_ylim()
    span = max(ymax - ymin, 1e-9)
    bracket_y = ymax + 0.05 * span
    height = 0.025 * span
    ax.plot(
        [0, 0, 1, 1],
        [bracket_y, bracket_y + height, bracket_y + height, bracket_y],
        color="black",
        linewidth=1.0,
        clip_on=False,
    )
    ax.text(
        0.5,
        bracket_y + height + 0.015 * span,
        significance_text(p),
        ha="center",
        va="bottom",
        fontsize=8.8,
    )
    ax.set_ylim(ymin, ymax + 0.18 * span)


def paired_panel(ax, df, metric, conditions, ylabel, title, seed=0):
    piv = df.pivot(index="training_seed", columns="condition", values=metric)
    piv = piv[[c for c in conditions if c in piv.columns]].dropna()
    for _, row in piv.iterrows():
        ax.plot([0, 1], row.to_numpy(), color="0.78", lw=0.8, alpha=0.50, zorder=1)
    for i, c in enumerate(conditions):
        vals = piv[c].to_numpy(float)
        x = np.full(len(vals), i) + np.linspace(-0.05, 0.05, len(vals))
        color = CONDITION_COLORS[i]
        ax.scatter(
            x,
            vals,
            s=25,
            color=color,
            alpha=0.68,
            edgecolor="white",
            linewidth=0.35,
            zorder=2,
        )
        m, lo, hi = bootstrap(vals, seed + i)
        ax.errorbar(
            i,
            m,
            yerr=[[m - lo], [hi - m]],
            fmt="D",
            ms=6.5,
            color="black",
            ecolor="black",
            markerfacecolor=color,
            markeredgecolor="black",
            markeredgewidth=0.8,
            capsize=3,
            lw=1.3,
            zorder=4,
        )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Intact", "Shuffled"])
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="center", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    paired_difference = piv[conditions[0]].to_numpy(float) - piv[conditions[1]].to_numpy(float)
    add_significance(ax, paired_signflip_p(paired_difference, seed=10000 + seed))


def draw_weight_state(ax, center, weights, title, *, radius=0.28):
    """Draw one E neuron and equal-distance E targets with weight-coded edges."""
    angles = np.linspace(0, 2 * np.pi, len(weights), endpoint=False)
    targets = np.column_stack(
        [center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles)]
    )
    cmap = plt.get_cmap("YlOrRd")
    norm = Normalize(vmin=0.0, vmax=1.0)
    for target, weight in zip(targets, weights):
        ax.plot(
            [center[0], target[0]],
            [center[1], target[1]],
            color=cmap(norm(weight)),
            lw=1.5 + 5.0 * weight,
            solid_capstyle="round",
            zorder=1,
        )
        ax.add_patch(Circle(target, 0.030, facecolor="white", edgecolor="#333333", lw=1.1, zorder=3))
        ax.text(*target, "E", ha="center", va="center", fontsize=7.2, fontweight="bold", zorder=4)
    ax.add_patch(Circle(center, 0.050, facecolor="#333333", edgecolor="white", lw=1.2, zorder=5))
    ax.text(*center, "E", color="white", ha="center", va="center", fontsize=9, fontweight="bold", zorder=6)
    ax.text(
        center[0],
        center[1] + radius + 0.105,
        title,
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="semibold",
    )


def draw_shuffle_schematic(ax):
    ax.set_xlim(0, 2.0)
    ax.set_ylim(0, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("A  Distance-matched E→E weight shuffle", loc="center", fontweight="bold")

    before = np.asarray([0.95, 0.82, 0.68, 0.34, 0.16, 0.12, 0.22, 0.48])
    after = before[np.asarray([4, 1, 6, 3, 0, 7, 2, 5])]
    draw_weight_state(ax, np.asarray([0.48, 0.47]), before, "Intact E→E weights")
    draw_weight_state(ax, np.asarray([1.52, 0.47]), after, "Shuffled E→E weights")

    ax.add_patch(
        FancyArrowPatch(
            (0.86, 0.47),
            (1.14, 0.47),
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=2.0,
            color="#222222",
            zorder=8,
        )
    )
    ax.text(1.0, 0.54, "Shuffle", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.text(
        1.0,
        0.08,
        "Same E→E weights and distances; directions are permuted",
        ha="center",
        va="center",
        fontsize=9.2,
    )

    x0, x1, y = 0.73, 1.27, 0.16
    gradient = np.linspace(0, 1, 128)[None, :]
    ax.imshow(
        gradient,
        extent=[x0, x1, y - 0.018, y + 0.018],
        cmap="YlOrRd",
        origin="lower",
        aspect="auto",
        zorder=2,
    )
    ax.text(x0 - 0.03, y, "Weak", ha="right", va="center", fontsize=7.8)
    ax.text(x1 + 0.03, y, "Strong", ha="left", va="center", fontsize=7.8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2] / "results"))
    p.add_argument("--analysis-dir", default=str(Path(__file__).resolve().parents[2] / "results/shuffle_control"))
    p.add_argument("--conditions", default="Trajectory_trained,Trajectory_shuffled")
    args = p.parse_args()
    out = Path(args.analysis_dir)
    conditions = [x.strip() for x in args.conditions.split(",") if x.strip()]
    completion = pd.read_csv(out / "shuffle_completion_by_seed.csv")
    spontaneous = pd.read_csv(out / "shuffle_spontaneous_metrics.csv")

    manifest_path = Path(args.results_root) / "shuffle_weight_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    struct_rows = []
    for item in manifest:
        struct_rows.append(
            {
                "training_seed": item["training_seed"],
                "condition": conditions[0],
                "direction_alignment": item["intact_direction_metrics"]["direction_alignment"],
            }
        )
        struct_rows.append(
            {
                "training_seed": item["training_seed"],
                "condition": conditions[1],
                "direction_alignment": item["shuffled_direction_metrics"]["direction_alignment"],
            }
        )
    structure = pd.DataFrame(struct_rows)

    fig = plt.figure(figsize=(12.2, 7.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 3)
    ax_a = fig.add_subplot(grid[0, 0:2])
    ax_b = fig.add_subplot(grid[0, 2])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])
    ax_e = fig.add_subplot(grid[1, 2])

    draw_shuffle_schematic(ax_a)
    paired_panel(
        ax_b, structure, "direction_alignment", conditions,
        "Weight-change direction alignment", "B  Directional weight change", 1,
    )
    paired_panel(
        ax_c, spontaneous, "fv", conditions,
        "Spontaneous FV", "C  Spontaneous-evoked alignment", 3,
    )
    paired_panel(
        ax_d, spontaneous, "ordered_event_rate_hz", conditions,
        "Ordered replay events (Hz)", "D  Replay frequency", 5,
    )
    paired_panel(
        ax_e, completion, "cue_off_direction_tau", conditions,
        "Cue-off direction Kendall $\\tau$", "E  Cue-off path completion", 11,
    )

    fig.savefig(out / "figS_shuffle_control.pdf", bbox_inches="tight")
    fig.savefig(out / "figS_shuffle_control.png", dpi=300, bbox_inches="tight")
    print(out / "figS_shuffle_control.pdf")


if __name__ == "__main__":
    main()
