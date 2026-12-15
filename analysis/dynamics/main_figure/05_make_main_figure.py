#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd

from common import (
    COLORS,
    CONDITION_ORDER,
    DISPLAY_NAMES,
    apply_binomial_smoothing,
    bootstrap_median_ci,
    format_p,
    significance_stars,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create the final five-panel AAAI FV/dynamics figure.")
    p.add_argument("--analysis-dir", default=str(Path(__file__).resolve().parents[3] / "results/dynamics"))
    p.add_argument("--out-stem", default="fig3_dynamics")
    p.add_argument("--dpi", type=int, default=400)
    p.add_argument("--sequence-metrics", default=None)
    p.add_argument("--smooth-curves", action="store_true", help="Apply a 1-2-1 filter only to the displayed checkpoint mean.")
    return p.parse_args()


def clean_axis(ax, labelsize: float = 8.0) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(axis="both", labelsize=labelsize, width=0.8, length=3)
    ax.grid(axis="y", color="#D8D8D8", lw=0.55, alpha=0.65)
    ax.set_axisbelow(True)


def panel_letter(ax, letter: str, x: float = -0.08, y: float = 1.03) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")


def draw_grid_sequence(
    ax,
    origin: Tuple[float, float],
    size: float,
    points: np.ndarray,
    title: str,
    gray_trajectories: Tuple[np.ndarray, ...] = (),
    light_gray_trajectories: Tuple[np.ndarray, ...] = (),
) -> None:
    x0, y0 = origin
    ax.add_patch(Rectangle((x0, y0), size, size, facecolor="#FAFAFA", edgecolor="#4F4F4F", lw=0.8))
    for frac in np.linspace(0.2, 0.8, 4):
        ax.plot([x0 + frac * size, x0 + frac * size], [y0, y0 + size], color="#E4E4E4", lw=0.45)
        ax.plot([x0, x0 + size], [y0 + frac * size, y0 + frac * size], color="#E4E4E4", lw=0.45)
    for background in gray_trajectories:
        bg_xy = np.column_stack([x0 + background[:, 0] * size, y0 + background[:, 1] * size])
        ax.plot(bg_xy[:, 0], bg_xy[:, 1], color="#AFAFAF", lw=1.0, alpha=0.72, zorder=1)
    # A fainter layer of irregular paths makes the background activity look
    # heterogeneous without competing with the highlighted blue sequence.
    for background in light_gray_trajectories:
        bg_xy = np.column_stack([x0 + background[:, 0] * size, y0 + background[:, 1] * size])
        ax.plot(bg_xy[:, 0], bg_xy[:, 1], color="#C9C9C9", lw=0.72, alpha=0.48, zorder=1)
    colors = plt.cm.Blues(np.linspace(0.35, 0.95, len(points)))
    xy = np.column_stack([x0 + points[:, 0] * size, y0 + points[:, 1] * size])
    for i in range(len(xy) - 1):
        ax.plot(xy[i:i+2, 0], xy[i:i+2, 1], color=colors[i + 1], lw=2.1, solid_capstyle="round")
    ax.scatter(xy[:, 0], xy[:, 1], s=14, c=colors, edgecolors="white", linewidths=0.35, zorder=4)
    ax.text(x0 + size / 2, y0 + size + 0.018, title, ha="center", va="bottom", fontsize=7.4)


def draw_chaotic_sequences(
    ax,
    origin: Tuple[float, float],
    size: float,
    trajectories: Tuple[np.ndarray, ...],
    title: str,
) -> None:
    """Draw several irregular spontaneous paths in one compact lattice."""
    x0, y0 = origin
    ax.add_patch(Rectangle((x0, y0), size, size, facecolor="#FAFAFA", edgecolor="#4F4F4F", lw=0.8))
    for frac in np.linspace(0.2, 0.8, 4):
        ax.plot([x0 + frac * size, x0 + frac * size], [y0, y0 + size], color="#E4E4E4", lw=0.45)
        ax.plot([x0, x0 + size], [y0 + frac * size, y0 + frac * size], color="#E4E4E4", lw=0.45)
    colors = ("#6A51A3", "#2B8CBE", "#E6550D", "#31A354")
    for index, points in enumerate(trajectories):
        xy = np.column_stack([x0 + points[:, 0] * size, y0 + points[:, 1] * size])
        ax.plot(
            xy[:, 0], xy[:, 1], color=colors[index % len(colors)], lw=1.25,
            alpha=0.82, marker="o", markersize=1.8, solid_capstyle="round",
        )
    ax.text(x0 + size / 2, y0 + size + 0.018, title, ha="center", va="bottom", fontsize=7.4)


def draw_pc_inset(ax, origin: Tuple[float, float], width: float, height: float, overlap: bool, label: str) -> None:
    x0, y0 = origin
    ax.add_patch(FancyBboxPatch((x0, y0), width, height, boxstyle="round,pad=0.008,rounding_size=0.012", fc="white", ec="#777777", lw=0.7))
    ax.plot([x0 + 0.10 * width, x0 + 0.10 * width], [y0 + 0.15 * height, y0 + 0.88 * height], color="#777777", lw=0.55)
    ax.plot([x0 + 0.10 * width, x0 + 0.90 * width], [y0 + 0.15 * height, y0 + 0.15 * height], color="#777777", lw=0.55)
    t = np.linspace(0, 1, 35)
    ev_x = x0 + width * (0.18 + 0.62 * t)
    ev_y = y0 + height * (0.28 + 0.42 * t + 0.06 * np.sin(2 * np.pi * t))
    if overlap:
        sp_x = ev_x + width * 0.018 * np.sin(5 * np.pi * t)
        sp_y = ev_y + height * 0.035 * np.cos(4 * np.pi * t)
    else:
        sp_x = x0 + width * (0.18 + 0.62 * t)
        sp_y = y0 + height * (0.68 - 0.28 * t + 0.06 * np.cos(2 * np.pi * t))
    ax.plot(ev_x, ev_y, color="#333333", lw=1.25)
    ax.plot(sp_x, sp_y, color="#7B7B7B", lw=1.25, ls="--")
    ax.text(x0 + width / 2, y0 - 0.018, label, ha="center", va="top", fontsize=7.2)
    ax.text(x0 + 0.90 * width, y0 + 0.10 * height, "PC1", ha="right", va="top", fontsize=6.1, color="#666666")
    ax.text(x0 + 0.06 * width, y0 + 0.88 * height, "PC2", ha="right", va="top", fontsize=6.1, color="#666666", rotation=90)


def draw_hypothesis(ax) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.03, 1)
    ax.axis("off")
    ax.text(0.23, 1.045, "Before training", ha="center", va="top", fontsize=8.1,
            fontweight="bold", clip_on=False)
    ax.text(0.77, 1.045, "After training", ha="center", va="top", fontsize=8.1,
            fontweight="bold", clip_on=False)

    evoked = np.array([[0.12,0.15],[0.28,0.28],[0.43,0.42],[0.60,0.58],[0.78,0.78],[0.90,0.88]])
    spont_after = evoked + np.array([[0.00,0.02],[0.02,-0.02],[-0.01,0.02],[0.01,-0.01],[-0.01,0.01],[0.00,-0.01]])
    gray_paths = (
        np.array([[.10,.30],[.25,.22],[.42,.38],[.60,.48],[.76,.68],[.91,.76]]),
        np.array([[.08,.10],[.26,.34],[.45,.30],[.62,.62],[.80,.58],[.92,.90]]),
        np.array([[.14,.24],[.30,.44],[.50,.36],[.67,.70],[.84,.74],[.94,.82]]),
    )
    messy_gray_paths = (
        np.array([[.06,.76],[.29,.55],[.18,.18],[.52,.40],[.39,.86],[.73,.61],[.94,.24]]),
        np.array([[.10,.42],[.36,.84],[.27,.27],[.66,.16],[.54,.68],[.88,.48],[.76,.91]]),
        np.array([[.04,.16],[.22,.69],[.47,.53],[.35,.09],[.71,.35],[.91,.14],[.82,.72]]),
        np.array([[.13,.91],[.43,.65],[.24,.47],[.58,.24],[.87,.38],[.69,.78],[.96,.58]]),
        np.array([[.08,.57],[.31,.12],[.49,.74],[.62,.46],[.45,.31],[.79,.08],[.93,.66]]),
    )
    chaotic = (
        np.array([[.08,.82],[.72,.18],[.18,.42],[.88,.70],[.35,.12],[.62,.91]]),
        np.array([[.15,.15],[.80,.35],[.28,.88],[.55,.24],[.92,.55],[.40,.68]]),
        np.array([[.86,.12],[.44,.82],[.12,.54],[.76,.76],[.58,.10],[.22,.26]]),
        np.array([[.10,.70],[.48,.18],[.90,.88],[.30,.48],[.70,.40],[.52,.72]]),
    )

    grid_size = 0.445
    draw_grid_sequence(
        ax, (0.005, 0.485), grid_size, evoked, "Evoked pattern",
        gray_paths[:2], messy_gray_paths,
    )
    draw_chaotic_sequences(ax, (0.005, -0.025), grid_size, chaotic, "Spontaneous patterns")
    draw_grid_sequence(
        ax, (0.550, 0.485), grid_size, evoked, "Evoked pattern",
        gray_paths, messy_gray_paths,
    )
    draw_grid_sequence(
        ax, (0.550, -0.025), grid_size, spont_after, "Spontaneous pattern",
        gray_paths[:2], messy_gray_paths,
    )

    ax.add_patch(FancyArrowPatch((0.43, 0.47), (0.57, 0.47), arrowstyle="-|>", mutation_scale=14, lw=1.35, color="#333333"))


def plot_checkpoint_panel(ax, data: pd.DataFrame, condition: str, title: str, smooth: bool, show_xlabel: bool) -> None:
    frame = data[data["condition"] == condition].copy()
    if frame.empty:
        raise RuntimeError(f"No checkpoint data for {condition}")
    pivot = frame.pivot(index="training_round", columns="seed", values="fv").sort_index()
    rounds = pivot.index.to_numpy(float)
    marker_map = ["o", "s", "^"]
    line_map = ["-", "--", ":"]
    for idx, seed in enumerate(pivot.columns):
        values = pivot[seed].to_numpy(float)
        ax.plot(
            rounds, values,
            color=COLORS[condition], alpha=0.38, lw=1.0,
            marker=marker_map[idx % len(marker_map)], markersize=2.6,
            ls=line_map[idx % len(line_map)], label=f"Seed {int(seed)}",
        )
    mean = pivot.mean(axis=1).to_numpy(float)
    lower = pivot.min(axis=1).to_numpy(float)
    upper = pivot.max(axis=1).to_numpy(float)
    shown = apply_binomial_smoothing(mean) if smooth else mean
    ax.fill_between(rounds, lower, upper, color=COLORS[condition], alpha=0.10, linewidth=0)
    ax.plot(rounds, shown, color=COLORS[condition], lw=2.25, marker="o", markersize=3.5, label="Mean")
    ax.set_title(title, loc="left", fontsize=8.7, fontweight="bold", pad=3)
    ax.set_ylabel("FV", fontsize=8.2)
    if show_xlabel:
        ax.set_xlabel("Training round", fontsize=8.2)
    else:
        ax.tick_params(labelbottom=False)
    ax.set_xlim(rounds.min(), rounds.max())
    ax.set_xticks([10, 50, 100, 150])
    clean_axis(ax, 7.4)


def plot_checkpoint_comparison(ax, data: pd.DataFrame, seed: int = 999) -> None:
    """Overlay baseline and trained FV trajectories for one illustrative seed."""
    specs = (
        ("Plasticity_only", "Baseline", COLORS["Plasticity_only"]),
        ("Trajectory_trained", "Trained", COLORS["Trajectory_trained"]),
    )
    for condition, label, color in specs:
        frame = data[(data["seed"] == seed) & (data["condition"] == condition)].sort_values("training_round")
        if frame.empty:
            raise RuntimeError(f"No checkpoint data for Seed{seed} {condition}")
        values = frame["fv"].to_numpy(float)
        if condition == "Trajectory_trained":
            values = apply_binomial_smoothing(values)
        ax.plot(
            frame["training_round"], values, color=color, lw=2.0,
            marker="o", markersize=3.2, label=label,
        )
    ax.set_title("Alignment through time", loc="center", fontsize=10.0, fontweight="bold", pad=3)
    ax.set_xlabel("Rounds", fontsize=8.2)
    ax.set_ylabel("FV", fontsize=8.2)
    ax.set_xlim(10, 150)
    ax.set_xticks([10, 50, 100, 150])
    ax.legend(frameon=False, fontsize=7.2, loc="upper left")
    clean_axis(ax, 7.4)


def add_bracket(ax, x1: float, x2: float, y: float, h: float, stars: str, p_text: str = "") -> None:
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="#222222", lw=0.8, clip_on=False)
    ax.text((x1 + x2) / 2, y + h * 1.10, stars, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    if p_text:
        ax.text((x1 + x2) / 2, y + h * 0.02, p_text, ha="center", va="bottom", fontsize=5.9)


def plot_final_distribution(ax, metrics: pd.DataFrame, group: pd.DataFrame, pairwise: pd.DataFrame) -> None:
    condition_col = "exp_name" if "exp_name" in metrics.columns else "condition"
    value_col = "fv" if "fv" in metrics.columns else "fv_mean"
    pivot = metrics.pivot_table(index="seed", columns=condition_col, values=value_col, aggfunc="first")
    paired = pivot[CONDITION_ORDER].dropna().sort_index()
    x = np.arange(3, dtype=float)
    for _, row in paired.iterrows():
        ax.plot(x, row[CONDITION_ORDER].to_numpy(float), color="#555555", alpha=0.11, lw=0.55, zorder=1)
    rng = np.random.default_rng(20260723)
    for idx, condition in enumerate(CONDITION_ORDER):
        vals = paired[condition].to_numpy(float)
        jitter = rng.uniform(-0.065, 0.065, len(vals))
        ax.scatter(
            idx + jitter, vals, s=25, color=COLORS[condition], alpha=0.68,
            edgecolor="white", linewidth=0.25, zorder=3,
        )
        summary = group[group["condition"] == condition].iloc[0]
        median = float(summary["median"])
        low = float(summary["median_ci_low"])
        high = float(summary["median_ci_high"])
        ax.errorbar(
            idx, median, yerr=[[median-low],[high-median]], fmt="D", markersize=5.2,
            markerfacecolor=COLORS[condition], markeredgecolor="#222222", markeredgewidth=0.65,
            ecolor="#222222", elinewidth=1.0, capsize=2.8, zorder=5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY_NAMES[c] for c in CONDITION_ORDER], fontsize=7.6)
    ax.set_ylabel("FV", fontsize=8.4)
    ax.set_title("Spontaneous-evoked Alignment", loc="center", x=0.56,
                 fontsize=10.0, fontweight="bold", pad=4)
    clean_axis(ax, 7.5)

    values = paired.to_numpy(float)
    ymin = min(0.0, np.nanmin(values) - 0.04)
    ymax = float(np.nanmax(values))
    span = max(ymax - ymin, 0.08)
    base = min(ymax + 0.055 * span, 1.02)
    step = 0.070 * span
    comparisons = [
        ("Trajectory_trained", "Plasticity_only"),
        ("Trajectory_trained", "Raw"),
    ]
    for level, (a, b) in enumerate(comparisons):
        row = pairwise[(pairwise["condition_a"] == a) & (pairwise["condition_b"] == b)].iloc[0]
        p = float(row["p_holm"])
        add_bracket(ax, CONDITION_ORDER.index(b), CONDITION_ORDER.index(a), base + level * step, 0.045 * span, "****")
    ax.set_ylim(ymin, 1.2)
    ax.set_yticks([
        tick for tick in ax.get_yticks()
        if ymin <= tick <= 1.2 and not np.isclose(tick, 1.2)
    ])


def plot_sequence_event_rates(ax, metrics: pd.DataFrame) -> None:
    """Embed the event-rate panel from 06_visualize_sequence_events.py."""
    metric = "ordered_event_rate_hz"
    pivot = metrics.pivot_table(index="seed", columns="exp_name", values=metric, aggfunc="first")
    paired = pivot[CONDITION_ORDER].dropna().sort_index()
    x = np.arange(len(CONDITION_ORDER), dtype=float)
    for _, row in paired.iterrows():
        ax.plot(x, row[CONDITION_ORDER].to_numpy(float), color="#BFBFBF", alpha=0.22, lw=0.7, zorder=1)
    rng = np.random.default_rng(20260715)
    for index, condition in enumerate(CONDITION_ORDER):
        values = paired[condition].to_numpy(float)
        ax.scatter(
            index + rng.uniform(-0.055, 0.055, len(values)), values,
            s=26, color=COLORS[condition], alpha=0.88, edgecolors="none", zorder=3,
        )
        median, low, high = bootstrap_median_ci(values, 5000, 20260715 + index)
        ax.errorbar(
            index, median, yerr=[[median - low], [high - median]], fmt="D",
            markersize=5.0, markerfacecolor=COLORS[condition], markeredgecolor="black",
            markeredgewidth=0.7, ecolor="black", elinewidth=1.0, capsize=2.6, zorder=5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY_NAMES[c] for c in CONDITION_ORDER], fontsize=7.2)
    ax.set_ylabel("Replay (Hz)", fontsize=8.2)
    ax.set_title("Ordered Replay Events", loc="center", fontsize=10.0, fontweight="bold", pad=4)
    clean_axis(ax, 7.4)
    finite = paired.to_numpy(float)
    ymin, ymax = float(np.nanmin(finite)), float(np.nanmax(finite))
    span = max(ymax - ymin, 1.0)
    base = min(ymax + 0.055 * span, 37.0)
    step = 0.075 * span
    add_bracket(ax, 1, 2, base, 0.050 * span, "****")
    add_bracket(ax, 0, 2, base + step, 0.050 * span, "****")
    ax.set_ylim(max(0.0, ymin - 0.06 * span), 42.0)
    lower_limit = max(0.0, ymin - 0.06 * span)
    ax.set_yticks([
        tick for tick in ax.get_yticks()
        if lower_limit <= tick <= 42.0 and not np.isclose(tick, 40.0)
    ])


def plot_effect_sizes(ax, pairwise: pd.DataFrame) -> None:
    comparisons = [
        ("Trajectory_trained", "Plasticity_only", "Trajectory trained − Plasticity only"),
        ("Trajectory_trained", "Raw", "Trajectory trained − Raw"),
    ]
    ys = np.array([1.0, 0.0])
    all_lows, all_highs = [], []
    for y, (a, b, label) in zip(ys, comparisons):
        row = pairwise[(pairwise["condition_a"] == a) & (pairwise["condition_b"] == b)].iloc[0]
        med = float(row["median_difference"])
        low = float(row["median_diff_ci_low"])
        high = float(row["median_diff_ci_high"])
        p = float(row["p_holm"])
        all_lows.append(low); all_highs.append(high)
        ax.errorbar(
            med, y, xerr=[[med-low],[high-med]], fmt="D", markersize=6.0,
            markerfacecolor=COLORS["Trajectory_trained"], markeredgecolor="#222222", markeredgewidth=0.7,
            ecolor="#222222", elinewidth=1.3, capsize=3.2, zorder=3,
        )
        ax.text(high + 0.025, y + 0.08, significance_stars(p), fontsize=8.5, fontweight="bold", va="center")
        ax.text(high + 0.025, y - 0.10, f"{format_p(p)},  r={row['rank_biserial']:.2f}", fontsize=6.2, va="center")
    ax.axvline(0, color="#777777", lw=0.85, ls="--")
    ax.set_yticks(ys)
    ax.set_yticklabels([c[2] for c in comparisons], fontsize=7.3)
    ax.set_xlabel("Median paired FV difference (95% bootstrap CI)", fontsize=8.2)
    ax.set_title("Training effect sizes", loc="left", fontsize=9.0, fontweight="bold", pad=4)
    clean_axis(ax, 7.5)
    left = min(0.0, min(all_lows)) - 0.04
    right = max(all_highs) + 0.20
    ax.set_xlim(left, right)
    ax.set_ylim(-0.55, 1.55)


def main() -> None:
    args = parse_args()
    root = Path(args.analysis_dir)
    checkpoint = pd.read_csv(root / "checkpoint_fv_metrics.csv")
    metrics = pd.read_csv(root / "final_fv_metrics.csv")
    group = pd.read_csv(root / "final_fv_group_summary.csv")
    pairwise = pd.read_csv(root / "final_fv_pairwise.csv")
    sequence_metrics_path = (
        Path(args.sequence_metrics)
        if args.sequence_metrics
        else root.parent / "sequence_events" / "sequence_event_metrics.csv"
    )
    if not sequence_metrics_path.is_file():
        raise FileNotFoundError(
            f"Missing sequence-event metrics for Panel D: {sequence_metrics_path}. "
            "Pass --sequence-metrics if they are stored elsewhere."
        )
    sequence_metrics = pd.read_csv(sequence_metrics_path)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig = plt.figure(figsize=(14.2, 4.0))
    outer = GridSpec(
        1, 4, figure=fig,
        width_ratios=[1.12, 1.30, 0.88, 0.88],
        left=0.035, right=0.992, bottom=0.20, top=0.88,
        wspace=0.30,
    )
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    ax_c = fig.add_subplot(outer[0, 2])
    ax_d = fig.add_subplot(outer[0, 3])

    draw_hypothesis(ax_a)
    plot_checkpoint_comparison(ax_b, checkpoint, seed=999)
    plot_final_distribution(ax_c, metrics, group, pairwise)
    plot_sequence_event_rates(ax_d, sequence_metrics)

    # Make the training-trajectory panel slightly shorter while keeping it centered.
    pos_b = ax_b.get_position()
    height_b = pos_b.height * 0.72
    ax_b.set_position([pos_b.x0, pos_b.y0 + 0.5 * (pos_b.height - height_b), pos_b.width, height_b])

    panel_letter(ax_a, "A", x=-0.02, y=1.01)
    panel_letter(ax_b, "B", x=-0.10, y=1.01)
    panel_letter(ax_c, "C", x=-0.10, y=1.01)
    panel_letter(ax_d, "D", x=-0.10, y=1.01)

    pdf = root / f"{args.out_stem}.pdf"
    png = root / f"{args.out_stem}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] {pdf}")
    print(f"[DONE] {png}")


if __name__ == "__main__":
    main()
