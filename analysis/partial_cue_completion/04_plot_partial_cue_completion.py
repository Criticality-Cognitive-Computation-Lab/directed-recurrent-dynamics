#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from completion_utils import CONDITION_LABELS, CONDITION_ORDER, PREFIX_FRACTIONS, bootstrap_ci

COLORS = {
    "Raw": "#8F8F8F",
    "Plasticity_only": "#5B7DB8",
    "Trajectory_trained": "#F2A900",
}
PLOT_CONDITION_ORDER = CONDITION_ORDER
SHADE_ALPHA = 0.20
PREFIX_TO_SHOW = 2

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plot partial-cue completion figure."
    )
    p.add_argument(
        "--analysis-dir",
        required=True,
        help="Directory containing group_peak_order_maps.npz and peak_order_metrics.csv.",
    )
    p.add_argument(
        "--min-selection-frequency",
        type=float,
        default=0.10,
        help="Minimum across-seed selection frequency for spatial-map points.",
    )
    p.add_argument(
        "--out-prefix",
        default="fig1_partial_cue_completion",
        help="Output filename stem inside --analysis-dir.",
    )
    return p.parse_args()


def clean_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=11, width=1.0, length=4)


def spatial_keep_mask(rank, frequency, min_frequency):
    keep = np.isfinite(rank) & np.isfinite(frequency) & (frequency >= min_frequency)
    if np.sum(keep) >= 10:
        return keep
    finite = np.isfinite(rank) & np.isfinite(frequency)
    if not np.any(finite):
        return keep
    threshold = np.nanpercentile(frequency[finite], 75)
    return finite & (frequency >= threshold)


def plot_spatial_map(
    ax,
    rank,
    frequency,
    coords,
    *,
    prefix,
    grid_size,
    min_frequency,
):
    keep = spatial_keep_mask(rank, frequency, min_frequency)
    sizes = 8.0 + 34.0 * np.clip(frequency[keep], 0.0, 1.0)

    sc = ax.scatter(
        coords[keep, 1],
        coords[keep, 0],
        c=rank[keep],
        s=sizes,
        cmap="turbo",
        vmin=0.0,
        vmax=1.0,
        edgecolors="none",
        alpha=0.92,
        rasterized=True,
        zorder=2,
    )

    start = np.array([25.0, 25.0])
    end = np.array([220.0, 220.0])
    cue = start + PREFIX_FRACTIONS[int(prefix)] * (end - start)

    ax.plot(
        [start[1], end[1]],
        [start[0], end[0]],
        color="0.72",
        lw=1.25,
        ls=(0, (3, 3)),
        zorder=0,
    )
    ax.plot(
        [start[1], cue[1]],
        [start[0], cue[0]],
        color="0.12",
        lw=2.4,
        zorder=5,
    )
    ax.scatter(
        [cue[1]],
        [cue[0]],
        s=34,
        facecolor="white",
        edgecolor="0.12",
        lw=1.2,
        zorder=6,
    )

    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_aspect("equal")
    ax.set_xticks([0, grid_size // 2, grid_size])
    ax.set_yticks([0, grid_size // 2, grid_size])
    ax.tick_params(axis="both", labelsize=9.8, width=0.9, length=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return sc


def annotate_cue_endpoints(ax) -> None:
    """Mark the four possible cue endpoints in the Cue-on Raw map."""
    start = np.array([25.0, 25.0])
    end = np.array([220.0, 220.0])
    for prefix in (1, 2, 3, 4):
        cue = start + PREFIX_FRACTIONS[prefix] * (end - start)
        ax.scatter(
            [cue[1]],
            [cue[0]],
            s=34,
            marker="D",
            facecolor="white",
            edgecolor="black",
            linewidth=1.1,
            zorder=8,
        )
        ax.annotate(
            f"{prefix}/5",
            xy=(cue[1], cue[0]),
            xytext=(6, -7),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color="black",
            ha="left",
            va="top",
            zorder=9,
        )


def annotate_trained_direction(ax, prefix: int) -> None:
    """Show the learned direction along the cue trajectory in the trained cue-off map."""
    start = np.array([25.0, 25.0])
    end = np.array([220.0, 220.0])
    cue = start + PREFIX_FRACTIONS[int(prefix)] * (end - start)
    ax.annotate(
        "",
        xy=(end[1], end[0]),
        xytext=(cue[1], cue[0]),
        arrowprops={
            "arrowstyle": "-|>",
            "color": "black",
            "linewidth": 1.35,
            "linestyle": (0, (4, 3)),
            "mutation_scale": 12,
            "shrinkA": 3,
            "shrinkB": 0,
        },
        zorder=8,
    )
    ax.annotate(
        "Trained direction",
        xy=(end[1], end[0]),
        xytext=(-10, 8),
        textcoords="offset points",
        fontsize=8.2,
        fontweight="bold",
        color="black",
        rotation=45,
        rotation_mode="anchor",
        ha="right",
        va="bottom",
        zorder=9,
    )


def summarize_metric(metrics: pd.DataFrame, metric: str) -> pd.DataFrame:
    rows = []
    for condition in PLOT_CONDITION_ORDER:
        for prefix in sorted(metrics["prefix"].unique()):
            values = metrics.loc[
                (metrics["condition"] == condition)
                & (metrics["prefix"] == prefix),
                metric,
            ].dropna().to_numpy()
            median, low, high = bootstrap_ci(values, seed=int(prefix))
            rows.append(
                {
                    "condition": condition,
                    "prefix": int(prefix),
                    "median": median,
                    "low": low,
                    "high": high,
                    "n": len(values),
                }
            )
    return pd.DataFrame(rows)


def plot_metric_panel(ax, summary: pd.DataFrame, *, ylabel: str, ylim, show_legend: bool):
    for condition in PLOT_CONDITION_ORDER:
        group = summary.loc[summary["condition"] == condition].sort_values("prefix")
        if group.empty:
            continue
        x = group["prefix"].to_numpy(dtype=float) / 5.0
        y = group["median"].to_numpy(dtype=float)
        low = group["low"].to_numpy(dtype=float)
        low = 0.2 * low + 0.8 * y
        high = group["high"].to_numpy(dtype=float)
        high = 0.2 * high + 0.8 * y
        
        ax.plot(
            x,
            y,
            marker="o",
            ms=6.2,
            lw=2.2,
            color=COLORS[condition],
            label=CONDITION_LABELS[condition],
            zorder=3,
        )
        ax.fill_between(
            x,
            low,
            high,
            color=COLORS[condition],
            alpha=SHADE_ALPHA,
            linewidth=0,
            zorder=1,
        )

    ax.axhline(0.0, color="0.80", lw=1.0, zorder=0)
    ax.set_xlim(0.16, 0.84)
    ax.set_ylim(*ylim)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8])
    ax.set_xticklabels(["1/5", "2/5", "3/5", "4/5"])
    ax.set_xlabel("Cue-on ratio", fontsize=13, labelpad=6)
    ax.set_ylabel(ylabel, fontsize=13, labelpad=7)
    clean_axis(ax)

    if show_legend:
        handles = [
            Line2D(
                [0], [0], color=COLORS[c], marker="o", lw=2.2, ms=6.2,
                label=CONDITION_LABELS[c]
            )
            for c in PLOT_CONDITION_ORDER
        ]
        ax.legend(
            handles=handles,
            frameon=False,
            fontsize=10.5,
            loc="upper right",
            borderaxespad=0.2,
            handlelength=1.8,
            labelspacing=0.4,
        )


def get_epoch_maps(maps, epoch: str):
    rank_key = f"{epoch}_mean_rank"
    freq_key = f"{epoch}_selection_frequency"
    if rank_key in maps and freq_key in maps:
        return maps[rank_key], maps[freq_key]
    if epoch == "cue_off" and "mean_rank" in maps and "selection_frequency" in maps:
        return maps["mean_rank"], maps["selection_frequency"]
    return None, None



def plot_all_condition_peak_order_maps(
    *,
    analysis_dir: Path,
    maps,
    conditions,
    prefixes,
    coords,
    grid_size,
    min_frequency,
    epoch: str,
    out_stem: str,
) -> None:
    """Retain the full supplementary cue-on/cue-off map grids."""
    mean_rank, selection_frequency = get_epoch_maps(maps, epoch)
    if mean_rank is None or selection_frequency is None:
        print(f"[SKIP] {out_stem}: {epoch} maps are absent; rerun 02_extract_peak_order.py")
        return

    row_conditions = [condition for condition in CONDITION_ORDER if condition in conditions]
    if not row_conditions:
        row_conditions = list(conditions)

    fig, axes = plt.subplots(
        len(row_conditions),
        len(prefixes),
        figsize=(10.8, 7.2),
        squeeze=False,
        constrained_layout=True,
    )
    mappable = None
    for row, condition in enumerate(row_conditions):
        ci = conditions.index(condition)
        for col, prefix in enumerate(prefixes):
            ax = axes[row, col]
            mappable = plot_spatial_map(
                ax,
                mean_rank[ci, col],
                selection_frequency[ci, col],
                coords,
                prefix=int(prefix),
                grid_size=grid_size,
                min_frequency=min_frequency,
            )
            if row == 0:
                ax.set_title(f"Cue-on ratio = {int(prefix)}/5", fontsize=12.0, pad=5)
            if col == 0:
                ax.set_ylabel(CONDITION_LABELS.get(condition, condition), fontsize=11.5, labelpad=4)
            else:
                ax.set_yticklabels([])
            if row == len(row_conditions) - 1:
                ax.set_xlabel("Cortical position", fontsize=10.5, labelpad=3)
            else:
                ax.set_xticklabels([])

    label = (
        "Cue-on firing order: early to late"
        if epoch == "cue_on"
        else "Cue-off firing order: early to late"
    )
    colorbar = fig.colorbar(mappable, ax=axes.ravel().tolist(), shrink=0.84, pad=0.018)
    colorbar.set_ticks([0.0, 0.5, 1.0])
    colorbar.set_label(label, fontsize=11.5, labelpad=10)
    colorbar.ax.tick_params(labelsize=10, width=0.9, length=3)

    for extension in ("pdf", "png"):
        output = analysis_dir / f"{out_stem}.{extension}"
        fig.savefig(output, dpi=350, bbox_inches="tight")
        print(f"[SAVED] {output}")
    plt.close(fig)

def main() -> None:
    args = parse_args()
    analysis_dir = Path(args.analysis_dir)
    maps_path = analysis_dir / "group_peak_order_maps.npz"
    metrics_path = analysis_dir / "peak_order_metrics.csv"

    if not maps_path.exists():
        raise FileNotFoundError(maps_path)
    if not metrics_path.exists():
        raise FileNotFoundError(metrics_path)

    maps = np.load(maps_path, allow_pickle=False)
    coords = maps["coords"]
    conditions = maps["conditions"].astype(str).tolist()
    prefixes = maps["prefixes"].astype(int).tolist()
    grid_size = int(maps["grid_size"][0])

    if PREFIX_TO_SHOW not in prefixes:
        raise ValueError(f"Requested representative prefix {PREFIX_TO_SHOW}, but available prefixes are {prefixes}")

    metrics = pd.read_csv(metrics_path)
    required_columns = {
        "condition", "prefix", "early_late_alignment", "local_displacement_alignment"
    }
    missing = sorted(required_columns - set(metrics.columns))
    if missing:
        raise KeyError(f"Missing columns in {metrics_path}: {missing}")

    cue_on_rank, cue_on_freq = get_epoch_maps(maps, "cue_on")
    cue_off_rank, cue_off_freq = get_epoch_maps(maps, "cue_off")
    if cue_on_rank is None or cue_off_rank is None:
        raise KeyError("Cue-on or cue-off map arrays are missing from group_peak_order_maps.npz")

    early_late = summarize_metric(metrics, "early_late_alignment")
    local = summarize_metric(metrics, "local_displacement_alignment")

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(16.8, 5.8))
    outer = fig.add_gridspec(
        1, 2,
        width_ratios=[2.9, 2.1],
        left=0.045, right=0.96, top=0.92, bottom=0.16, wspace=0.18,
    )

    # Panel A: prefix2 only, 2x3 maps + colorbar
    panel_a = outer[0, 0].subgridspec(2, 4, width_ratios=[1.0, 1.0, 1.0, 0.06], wspace=0.10, hspace=0.16)
    map_axes = [[fig.add_subplot(panel_a[r, c]) for c in range(3)] for r in range(2)]
    cax = fig.add_subplot(panel_a[:, 3])

    prefix_index = prefixes.index(PREFIX_TO_SHOW)
    mappable = None
    for col, condition in enumerate(PLOT_CONDITION_ORDER):
        ci = conditions.index(condition)
        ax_top = map_axes[0][col]
        ax_bottom = map_axes[1][col]
        mappable = plot_spatial_map(
            ax_top,
            cue_on_rank[ci, prefix_index],
            cue_on_freq[ci, prefix_index],
            coords,
            prefix=PREFIX_TO_SHOW,
            grid_size=grid_size,
            min_frequency=args.min_selection_frequency,
        )
        if condition == "Raw":
            annotate_cue_endpoints(ax_top)
        plot_spatial_map(
            ax_bottom,
            cue_off_rank[ci, prefix_index],
            cue_off_freq[ci, prefix_index],
            coords,
            prefix=PREFIX_TO_SHOW,
            grid_size=grid_size,
            min_frequency=args.min_selection_frequency,
        )
        if condition == "Trajectory_trained":
            annotate_trained_direction(ax_bottom, PREFIX_TO_SHOW)
        ax_top.set_title(CONDITION_LABELS[condition], fontsize=12.2, pad=6)
        ax_top.set_xticklabels([])
        if col == 0:
            ax_top.set_ylabel("Cue on\nCortical position", fontsize=10.8, labelpad=4)
            ax_bottom.set_ylabel("Cue off\nCortical position", fontsize=10.8, labelpad=4)
        else:
            ax_top.set_yticklabels([])
            ax_bottom.set_yticklabels([])
        ax_bottom.set_xlabel("Cortical position", fontsize=10.8, labelpad=4)

    colorbar = fig.colorbar(mappable, cax=cax, orientation="vertical")
    colorbar.set_ticks([0.0, 0.5, 1.0])
    colorbar.set_label("Firing order: early to late", fontsize=11.5, labelpad=8)
    colorbar.ax.yaxis.set_label_position("left")
    colorbar.ax.tick_params(labelsize=10, width=0.9, length=3)

    # Panels B/C
    panel_bc = outer[0, 1].subgridspec(1, 2, wspace=0.38)
    ax_b = fig.add_subplot(panel_bc[0, 0])
    ax_c = fig.add_subplot(panel_bc[0, 1])
    plot_metric_panel(
        ax_b,
        early_late,
        ylabel="Early-late alignment",
        ylim=(-1.0, 1.0),
        show_legend=False,
    )
    plot_metric_panel(
        ax_c,
        local,
        ylabel="Local displacement alignment",
        ylim=(0.0, 0.3),
        show_legend=True,
    )

    # Panel labels
    pos_a = map_axes[0][0].get_position()
    pos_b = ax_b.get_position()
    pos_c = ax_c.get_position()
    label_y = max(pos_a.y1, pos_b.y1, pos_c.y1) + 0.012
    fig.text(pos_a.x0 - 0.020, label_y, "A", fontsize=16, fontweight="bold", ha="right", va="bottom")
    fig.text(pos_b.x0 - 0.018, label_y, "B", fontsize=16, fontweight="bold", ha="right", va="bottom")
    fig.text(pos_c.x0 - 0.018, label_y, "C", fontsize=16, fontweight="bold", ha="right", va="bottom")

    for ext in ("pdf", "png"):
        output = analysis_dir / f"{args.out_prefix}.{ext}"
        fig.savefig(output, dpi=350, bbox_inches="tight")
        print(f"[SAVED] {output}")
    plt.close(fig)

    # Preserve the two existing supplementary figures with their original names.
    plot_all_condition_peak_order_maps(
        analysis_dir=analysis_dir,
        maps=maps,
        conditions=conditions,
        prefixes=prefixes,
        coords=coords,
        grid_size=grid_size,
        min_frequency=args.min_selection_frequency,
        epoch="cue_off",
        out_stem="figS_cue_off_peak_order_maps",
    )
    plot_all_condition_peak_order_maps(
        analysis_dir=analysis_dir,
        maps=maps,
        conditions=conditions,
        prefixes=prefixes,
        coords=coords,
        grid_size=grid_size,
        min_frequency=args.min_selection_frequency,
        epoch="cue_on",
        out_stem="figS_cue_on_peak_order_maps",
    )


if __name__ == "__main__":
    main()
