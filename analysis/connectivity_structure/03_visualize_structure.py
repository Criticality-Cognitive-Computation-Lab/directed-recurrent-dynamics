#!/usr/bin/env python3
"""Create the publication-style structural-plasticity figure."""
from __future__ import annotations

from pathlib import Path
import argparse
import copy
import os
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import ConnectionPatch, Rectangle
import numpy as np
import pandas as pd


COLORS: Dict[str, str] = {
    "Raw": "#8F8F8F",
    "Plasticity_only": "#5B7DB8",
    "Trajectory_trained": "#F2A900",
}

# Panel B deliberately uses a separate high-contrast palette so its structural
# categories cannot be confused with circuit conditions.
STRUCTURE_COLORS = {
    "Forward": "#D1495B",
    "Reverse": "#009E73",
    "Off-path": "#7E57C2",
}
LIGHT_GRAY = "#C7C7C7"
SIGNIFICANCE_COLOR = "#9E1B1B"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2] / "results"))
    p.add_argument("--output-dir", default=None)
    p.add_argument("--metrics", default=None)
    p.add_argument("--arrays", default=None)
    p.add_argument("--stats", default=None)
    p.add_argument("--trained-condition", default="Trajectory_trained")
    p.add_argument("--control-condition", default="Plasticity_only")
    p.add_argument("--out", default="fig2_directed_connectivity")
    p.add_argument("--dpi", type=int, default=400)
    return p.parse_args()


def bootstrap_ci(values: np.ndarray, seed: int = 0, n_boot: int = 10000) -> Tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    medians = np.empty(n_boot)
    for start in range(0, n_boot, 1000):
        stop = min(start + 1000, n_boot)
        idx = rng.integers(0, values.size, size=(stop - start, values.size))
        medians[start:stop] = np.median(values[idx], axis=1)
    low, high = np.percentile(medians, [2.5, 97.5])
    return float(np.median(values)), float(low), float(high)


def format_p(p: float) -> str:
    if not np.isfinite(p):
        return r"$p=\mathrm{NA}$"
    if p < 1e-4:
        return r"$p<10^{-4}$"
    if p < 1e-3:
        return rf"$p={p:.1e}$"
    return rf"$p={p:.3f}$"


def significance_stars(p: float) -> str:
    if not np.isfinite(p):
        return "n.s."
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "n.s."


def add_significance(
    ax,
    x1: float,
    x2: float,
    y: float,
    h: float,
    p: float,
    *,
    stars_size: float = 10.5,
    p_size: float = 7.5,
) -> None:
    ax.plot(
        [x1, x1, x2, x2],
        [y, y + h, y + h, y],
        color="black",
        lw=0.95,
        clip_on=False,
        zorder=8,
    )
    xc = (x1 + x2) / 2
    ax.annotate(
        format_p(p),
        xy=(xc, y + h),
        xytext=(0, 2),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=p_size,
        color="0.20",
        zorder=9,
    )
    ax.annotate(
        significance_stars(p),
        xy=(xc, y + h),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=stars_size,
        fontweight="bold",
        color=SIGNIFICANCE_COLOR,
        zorder=9,
    )


def get_p(stats_df: pd.DataFrame, family: str, comparison: str) -> float:
    row = stats_df[(stats_df.family == family) & (stats_df.comparison == comparison)]
    return float(row.iloc[0].p_holm) if len(row) else np.nan


def clean_axis(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3.5, width=0.9)


def robust_limits(values: np.ndarray, low: float = 1.0, high: float = 99.0) -> Tuple[float, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(x, [low, high])
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if lo >= hi:
        hi = lo + 1.0
    return float(lo), float(hi)


def draw_matrix(
    ax,
    matrix_ns: np.ndarray,
    support: np.ndarray,
    *,
    cmap,
    title: str,
    vmin: float | None = None,
    vmax: float | None = None,
    norm=None,
    show_y: bool = False,
):
    masked = np.ma.masked_where(~support, matrix_ns)
    ax.set_facecolor("#151515")
    image = ax.imshow(
        masked,
        origin="lower",
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
        aspect="equal",
        rasterized=True,
    )
    n = matrix_ns.shape[0]
    ticks = [0, max(0, n // 2), max(0, n - 1)]
    labels = ["1", str(ticks[1] + 1), str(n)]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_yticks(ticks)
    if show_y:
        ax.set_yticklabels(labels)
        ax.set_ylabel("Postsynaptic population")
    else:
        ax.set_yticklabels([])
    ax.set_xlabel("Presynaptic population")
    ax.set_title(title, fontweight="semibold", pad=7)
    ax.tick_params(length=2.5, width=0.8, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("0.25")
    return image


def add_center_zoom(
    ax,
    matrix_ns: np.ndarray,
    support: np.ndarray,
    *,
    cmap,
    vmin: float | None = None,
    vmax: float | None = None,
    norm=None,
) -> None:
    """Highlight and magnify the central part of a matrix in its lower-right corner."""
    n_rows, n_cols = matrix_ns.shape
    crop_size = max(6, int(round(min(n_rows, n_cols) * 0.20)))
    crop_size = min(crop_size, n_rows, n_cols)
    row0 = (n_rows - crop_size) // 2
    col0 = (n_cols - crop_size) // 2
    row1 = row0 + crop_size
    col1 = col0 + crop_size

    accent = "#00E5FF"
    # A dark halo keeps the source box legible on both bright and dark pixels.
    for linewidth, color in ((4.2, "#050505"), (2.2, accent)):
        ax.add_patch(
            Rectangle(
                (col0 - 0.5, row0 - 0.5),
                crop_size,
                crop_size,
                fill=False,
                edgecolor=color,
                linewidth=linewidth,
                zorder=7,
            )
        )

    inset = ax.inset_axes([0.48, 0.025, 0.50, 0.50], zorder=10)
    zoomed = np.ma.masked_where(
        ~support[row0:row1, col0:col1],
        matrix_ns[row0:row1, col0:col1],
    )
    inset.set_facecolor("#151515")
    inset.imshow(
        zoomed,
        origin="lower",
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
        aspect="equal",
        rasterized=True,
    )
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_color(accent)
        spine.set_linewidth(2.6)
    # Two high-contrast connectors make the source-to-magnification mapping explicit.
    for source, target in (
        ((col1 - 0.5, row0 - 0.5), (0, 0)),
        ((col1 - 0.5, row1 - 0.5), (0, crop_size - 1)),
    ):
        ax.add_artist(
            ConnectionPatch(
                xyA=source,
                coordsA=ax.transData,
                xyB=target,
                coordsB=inset.transData,
                color="#050505",
                linewidth=4.0,
                zorder=8,
                clip_on=False,
            )
        )
        ax.add_artist(
            ConnectionPatch(
                xyA=source,
                coordsA=ax.transData,
                xyB=target,
                coordsB=inset.transData,
                color=accent,
                linewidth=1.8,
                zorder=9,
                clip_on=False,
            )
        )


def add_panel_label(fig, ax, label: str, *, x_offset: float = 0.025, y_offset: float = 0.018) -> None:
    pos = ax.get_position()
    fig.text(
        pos.x0 - x_offset,
        pos.y1 + y_offset,
        label,
        ha="right",
        va="bottom",
        fontsize=14,
        fontweight="bold",
    )


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir or os.path.join(args.results_root, "structure_analysis"))
    metrics_path = Path(args.metrics or output_dir / "structure_metrics.csv")
    arrays_path = Path(args.arrays or output_dir / "structure_arrays.npz")
    stats_path = Path(args.stats or output_dir / "structure_stats.csv")

    df = pd.read_csv(metrics_path)
    stats_df = pd.read_csv(stats_path)
    arrays = np.load(arrays_path, allow_pickle=False)

    seeds = np.intersect1d(
        df.loc[df.condition == args.trained_condition, "seed"].to_numpy(int),
        df.loc[df.condition == args.control_condition, "seed"].to_numpy(int),
    )
    if len(seeds) < 2:
        raise RuntimeError("At least two matched seeds are required")

    trained_df = df[df.condition == args.trained_condition].set_index("seed").loc[seeds]
    control_df = df[df.condition == args.control_condition].set_index("seed").loc[seeds]

    if "initial_matrix" not in arrays.files:
        raise KeyError(
            "structure_arrays.npz does not contain initial_matrix. "
            "Rerun 01_compute_structure.py from this package."
        )
    initial = arrays["initial_matrix"].astype(float) * 1e3
    support = (
        arrays["interaction_support"].astype(bool)
        if "interaction_support" in arrays.files
        else np.isfinite(initial) & (initial != 0)
    )
    delta_key = f"delta_matrices__{args.trained_condition}"
    legacy_key = f"matrices__{args.trained_condition}"
    final_key = f"final_matrices__{args.trained_condition}"
    if delta_key in arrays.files:
        delta_stack = arrays[delta_key].astype(float) * 1e3
    elif legacy_key in arrays.files:
        delta_stack = arrays[legacy_key].astype(float) * 1e3
    else:
        raise KeyError(f"Missing {delta_key} and {legacy_key} in {arrays_path}")
    if final_key in arrays.files:
        final_stack = arrays[final_key].astype(float) * 1e3
    else:
        final_stack = initial[None, :, :] + delta_stack

    # Median across matched trained networks gives a robust population-level image.
    final = np.nanmedian(final_stack, axis=0)
    delta = np.nanmedian(delta_stack, axis=0)

    plt.rcParams.update(
        {
            "font.size": 10.2,
            "axes.titlesize": 11.0,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.8,
            "axes.linewidth": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(15.8, 5.15), constrained_layout=False)
    outer = fig.add_gridspec(
        1,
        3,
        width_ratios=[3.35, 1.12, 1.12],
        left=0.045,
        right=0.985,
        bottom=0.14,
        top=0.90,
        wspace=0.30,
    )

    # ------------------------------------------------------------------
    # A. Absolute before/after matrices and relative change matrix.
    # ------------------------------------------------------------------
    panel_a = outer[0, 0].subgridspec(
        2, 3, height_ratios=[1.0, 0.055], hspace=0.20, wspace=0.16
    )
    ax_a0 = fig.add_subplot(panel_a[0, 0])
    ax_a1 = fig.add_subplot(panel_a[0, 1])
    ax_a2 = fig.add_subplot(panel_a[0, 2])
    cax_abs = fig.add_subplot(panel_a[1, 0:2])
    cax_delta = fig.add_subplot(panel_a[1, 2])

    # High-contrast sequential map: larger absolute weights are shown in darker red.
    abs_cmap = copy.copy(plt.get_cmap("YlOrRd"))
    abs_cmap.set_bad("#151515")
    delta_cmap = copy.copy(plt.get_cmap("RdBu_r"))
    delta_cmap.set_bad("#151515")

    abs_values = np.concatenate([initial[support], final[support]])
    abs_vmin, abs_vmax = robust_limits(abs_values, 5.0, 95.0)
    delta_values = delta[support & np.isfinite(delta)]
    delta_vmin = float(np.min(delta_values)) if delta_values.size else -1.0
    delta_vmax = float(np.max(delta_values)) if delta_values.size else 1.0
    # Map each side independently so both the negative (blue) and positive (red)
    # ranges use their full color depth, with exactly zero fixed to white.
    scale = max(abs(delta_vmin), abs(delta_vmax), 1.0)
    if delta_vmin >= 0:
        delta_vmin = -np.finfo(float).eps * scale
    if delta_vmax <= 0:
        delta_vmax = np.finfo(float).eps * scale
    delta_norm = TwoSlopeNorm(vmin=delta_vmin, vcenter=0.0, vmax=delta_vmax)

    im0 = draw_matrix(
        ax_a0,
        initial,
        support,
        cmap=abs_cmap,
        title="Before training",
        vmin=abs_vmin,
        vmax=abs_vmax,
        show_y=True,
    )
    im1 = draw_matrix(
        ax_a1,
        final,
        support,
        cmap=abs_cmap,
        title="After training",
        vmin=abs_vmin,
        vmax=abs_vmax,
        show_y=False,
    )
    im2 = draw_matrix(
        ax_a2,
        delta,
        support,
        cmap=delta_cmap,
        title=r"Change $\Delta W$",
        norm=delta_norm,
        show_y=False,
    )
    cb_abs = fig.colorbar(im0, cax=cax_abs, orientation="horizontal")
    cb_abs.set_label("Absolute recurrent weight (nS)", labelpad=3)
    cb_abs.ax.tick_params(labelsize=8.5, length=2.5)
    cb_delta = fig.colorbar(im2, cax=cax_delta, orientation="horizontal")
    cb_delta.set_label(r"Weight change $\Delta W$ (nS)", labelpad=3)
    cb_delta.ax.tick_params(labelsize=8.5, length=2.5)

    for ax, matrix, image in (
        (ax_a0, initial, im0),
        (ax_a1, final, im1),
        (ax_a2, delta, im2),
    ):
        add_center_zoom(
            ax,
            matrix,
            support,
            cmap=image.cmap,
            norm=image.norm,
        )

    # Shift Panel A as one unit without changing its internal geometry.
    for panel_a_ax in (ax_a0, ax_a1, ax_a2, cax_abs, cax_delta):
        position = panel_a_ax.get_position()
        panel_a_ax.set_position(
            [position.x0, position.y0 + 0.025, position.width, position.height]
        )

    # ------------------------------------------------------------------
    # B. Current panel A: trajectory-specific weight-change selectivity.
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(outer[0, 1])
    metric_cols = ["forward_change_uS", "reverse_change_uS", "off_path_change_uS"]
    labels = ["Forward", "Reverse", "Off-path"]
    x_positions = np.arange(3, dtype=float)
    rng = np.random.default_rng(20260715)
    contrasts = []
    for i, (metric, label) in enumerate(zip(metric_cols, labels)):
        values = (trained_df[metric].to_numpy(float) - control_df[metric].to_numpy(float)) * 1e3
        contrasts.append(values)
        jitter = rng.uniform(-0.105, 0.105, size=len(values))
        ax_b.scatter(
            np.full(len(values), i) + jitter,
            values,
            s=31,
            color=STRUCTURE_COLORS[label],
            alpha=0.72,
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )
        med, low, high = bootstrap_ci(values, seed=100 + i)
        ax_b.errorbar(
            i,
            med,
            yerr=np.asarray([[med - low], [high - med]]),
            fmt="D",
            markersize=7.0,
            color="black",
            ecolor="black",
            markerfacecolor=STRUCTURE_COLORS[label],
            markeredgecolor="black",
            capsize=3.5,
            elinewidth=1.25,
            markeredgewidth=0.8,
            zorder=5,
        )
    ax_b.axhline(0, color=LIGHT_GRAY, lw=0.9, ls="--", zorder=1)
    ax_b.set_xticks(x_positions)
    ax_b.set_xticklabels(labels, rotation=18, ha="right")
    ax_b.set_ylabel("Training-specific weight change (nS)")
    ax_b.set_title("Selective forward potentiation", pad=8, fontweight="semibold")
    all_values = np.concatenate(contrasts)
    y_min = float(np.nanmin(all_values))
    y_max = float(np.nanmax(all_values))
    span = max(y_max - y_min, 1e-3)
    base = y_max + 0.15 * span
    p_fr = get_p(stats_df, "trajectory_specific_selectivity", "contrast forward vs reverse")
    p_fo = get_p(stats_df, "trajectory_specific_selectivity", "contrast forward vs off_path")
    add_significance(ax_b, 0, 1, base, 0.025 * span, p_fr)
    add_significance(ax_b, 0, 2, base + 0.31 * span, 0.025 * span, p_fo)
    ax_b.set_ylim(y_min - 0.12 * span, base + 0.58 * span)
    ax_b.set_xlim(-0.40, 2.40)
    clean_axis(ax_b)

    # ------------------------------------------------------------------
    # C. Current panel B: alignment with the trained direction.
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(outer[0, 2])
    control_alignment = control_df["direction_alignment"].to_numpy(float)
    trained_alignment = trained_df["direction_alignment"].to_numpy(float)
    valid = np.isfinite(control_alignment) & np.isfinite(trained_alignment)
    control_alignment = control_alignment[valid]
    trained_alignment = trained_alignment[valid]

    rng_pairs = np.random.default_rng(20260716)
    pair_jitter = rng_pairs.uniform(-0.050, 0.050, size=len(control_alignment))
    for y0, y1, jitter in zip(control_alignment, trained_alignment, pair_jitter):
        ax_c.plot(
            [0 + jitter, 1 + jitter],
            [y0, y1],
            color=LIGHT_GRAY,
            lw=0.75,
            alpha=0.62,
            zorder=1,
        )
    ax_c.scatter(
        np.zeros(len(control_alignment)) + pair_jitter,
        control_alignment,
        s=31,
        color=COLORS[args.control_condition],
        edgecolor="white",
        linewidth=0.35,
        alpha=0.80,
        zorder=3,
    )
    ax_c.scatter(
        np.ones(len(trained_alignment)) + pair_jitter,
        trained_alignment,
        s=31,
        color=COLORS[args.trained_condition],
        edgecolor="white",
        linewidth=0.35,
        alpha=0.88,
        zorder=3,
    )
    for i, (values, color) in enumerate(
        (
            (control_alignment, COLORS[args.control_condition]),
            (trained_alignment, COLORS[args.trained_condition]),
        )
    ):
        med, low, high = bootstrap_ci(values, seed=200 + i)
        ax_c.errorbar(
            i,
            med,
            yerr=np.asarray([[med - low], [high - med]]),
            fmt="D",
            markersize=7.0,
            color="black",
            ecolor="black",
            markerfacecolor=color,
            markeredgecolor="black",
            capsize=3.5,
            elinewidth=1.25,
            markeredgewidth=0.8,
            zorder=5,
        )
    p_alignment = get_p(
        stats_df,
        "trained_vs_plasticity_only",
        f"{args.trained_condition} - {args.control_condition}: direction_alignment",
    )
    ymax = float(np.nanmax(np.r_[control_alignment, trained_alignment]))
    ymin = float(np.nanmin(np.r_[control_alignment, trained_alignment]))
    span_c = max(ymax - ymin, 0.25)
    significance_y = min(ymax + 0.08 * span_c, 1.035)
    add_significance(ax_c, 0, 1, significance_y, 0.018 * span_c, p_alignment)
    ax_c.axhline(0, color=LIGHT_GRAY, lw=0.9, ls="--", zorder=1)
    ax_c.set_xlim(-0.38, 1.38)
    ax_c.set_ylim(max(-1.05, ymin - 0.12 * span_c), 1.25)
    ax_c.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["Plasticity\nonly", "Trajectory\ntrained"])
    ax_c.set_ylabel("Alignment with trained direction")
    ax_c.set_title("Directionally organized plasticity", pad=8, fontweight="semibold")
    clean_axis(ax_c)

    add_panel_label(fig, ax_a0, "A", x_offset=0.026, y_offset=0.020)
    add_panel_label(fig, ax_b, "B", x_offset=0.025, y_offset=0.020)
    add_panel_label(fig, ax_c, "C", x_offset=0.025, y_offset=0.020)

    output_dir.mkdir(parents=True, exist_ok=True)
    base_path = output_dir / args.out
    fig.savefig(base_path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base_path.with_suffix(".png"), dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    caption = r"""\textbf{Trajectory experience reorganizes recurrent connectivity.}
\textbf{A}, Median recurrent connectivity among trajectory-activated populations before
training, after trajectory training, and the corresponding change relative to the
initial network. Unsupported population pairs are shown in dark background.
\textbf{B}, Training-specific changes in forward, reverse, and distance-matched
off-trajectory connections. Points denote matched seeded networks; diamonds and
error bars show medians and bootstrap 95\% confidence intervals.
\textbf{C}, Alignment of the net positive recurrent-weight change with the trained
trajectory. Lines connect matched plasticity-only and trajectory-trained networks."""
    with open(output_dir / f"{args.out}_caption.tex", "w", encoding="utf-8") as f:
        f.write(caption + "\n")

    print(f"[DONE] {base_path.with_suffix('.pdf')}")
    print(f"[DONE] {base_path.with_suffix('.png')}")


if __name__ == "__main__":
    main()
