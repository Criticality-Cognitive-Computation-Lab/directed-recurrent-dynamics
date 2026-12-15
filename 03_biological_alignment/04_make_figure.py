#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline_utils import bootstrap_ci, ensure_dir


# -----------------------------
# Global style
# -----------------------------
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
    }
)

BIO_VISIBLE = "#1B7837"      # dark green
BIO_OCCLUDED = "#A6DBA0"     # light green

# keep group identity fixed across figures;
# use darker versions for cue-on / visible and lighter versions for cue-off / occluded.
SNN_DARK: Dict[str, str] = {
    "Raw": "#8F8F8F",
    "Plasticity_only": "#5B7DB8",
    "Trajectory_trained": "#F2A900",
}
SNN_LIGHT: Dict[str, str] = {
    "Raw": "#C8C8C8",
    "Plasticity_only": "#9FB6DE",
    "Trajectory_trained": "#F7CF6A",
}
CONDITION_LABELS: Dict[str, str] = {
    "Raw": "Raw",
    "Plasticity_only": "Plasticity only",
    "Trajectory_trained": "Trajectory trained",
}
CONDITIONS = ["Raw", "Plasticity_only", "Trajectory_trained"]
DECODER_VISIBLE = "#6A3D9A"
DECODER_OCCLUDED = "#B07CC6"
DARK = "#202020"
LIGHT = "#D7D7D7"


def clean_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3)


def label_panel(
    fig: plt.Figure,
    axes: Sequence[plt.Axes],
    label: str,
    title: str,
    *,
    y_offset: float = 0.095,
) -> None:
    """Place a centered panel heading above one axis or an axis group.

    Keeping the panel heading at figure level prevents it from overwriting the
    centered within-panel labels such as Visible/Occluded and Cue on/Cue off.
    """
    boxes = [ax.get_position() for ax in axes]
    left = min(box.x0 for box in boxes)
    right = max(box.x1 for box in boxes)
    top = max(box.y1 for box in boxes)
    fig.text(
        0.5 * (left + right),
        top + y_offset,
        f"{label}  {title}",
        ha="center",
        va="bottom",
        fontsize=plt.rcParams["axes.titlesize"],
        fontweight="bold",
    )


def jitter(n: int, width: float = 0.07, seed: int = 0) -> np.ndarray:
    if n <= 1:
        return np.zeros(n)
    rng = np.random.default_rng(seed)
    return rng.uniform(-width, width, size=n)


def median_ci(values: Sequence[float], seed: int = 0) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    return bootstrap_ci(arr, n_boot=10000, seed=seed)


def draw_summary(ax: plt.Axes, x: float, values: Sequence[float], color: str, seed: int, marker: str = "D") -> None:
    center, lo, hi = median_ci(values, seed)
    if not np.isfinite(center):
        return
    ax.errorbar(
        x,
        center,
        yerr=[[center - lo], [hi - center]],
        fmt=marker,
        markersize=9.0,
        markeredgecolor="white",
        markeredgewidth=0.9,
        color=color,
        capsize=3.0,
        lw=1.5,
        zorder=8,
    )


def p_text(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    return f"{p:.2e}" if p < 1e-3 else f"{p:.3f}"


def select_units_for_display(peak_tau: np.ndarray, order: np.ndarray, max_units: int = 170) -> np.ndarray:
    """Choose units so that displayed peak times span the full 0--1 range as evenly as possible."""
    order = np.asarray(order, dtype=int)
    if len(order) <= max_units:
        return order
    values = np.asarray(peak_tau, dtype=float)[:, order]
    mean_peak = np.nanmean(values, axis=0)
    valid = np.isfinite(mean_peak)
    order = order[valid]
    mean_peak = mean_peak[valid]
    if len(order) <= max_units:
        return order
    targets = np.linspace(np.nanmin(mean_peak), np.nanmax(mean_peak), max_units)
    chosen = []
    remaining = np.arange(len(order))
    for target in targets:
        if len(remaining) == 0:
            break
        idx_local = remaining[np.argmin(np.abs(mean_peak[remaining] - target))]
        chosen.append(idx_local)
        remaining = remaining[remaining != idx_local]
    chosen = np.array(sorted(set(chosen)), dtype=int)
    if len(chosen) < max_units:
        extras = np.setdiff1d(np.arange(len(order)), chosen)
        chosen = np.sort(np.concatenate([chosen, extras[: max_units - len(chosen)]]))
    return order[chosen[:max_units]]


def plot_order_cloud(
    ax: plt.Axes,
    peak_tau: np.ndarray,
    order: np.ndarray,
    *,
    title: str,
    color: str,
    show_ylabel: bool,
    max_units: int = 170,
) -> None:
    order = select_units_for_display(peak_tau, order, max_units=max_units)
    if len(order) == 0:
        ax.text(0.5, 0.5, "No detected order", ha="center", va="center")
        ax.set_axis_off()
        return
    values = np.asarray(peak_tau, dtype=float)[:, order]
    mean_peak = np.nanmean(values, axis=0)
    rows = np.arange(len(order))
    for row in rows:
        v = values[:, row]
        v = v[np.isfinite(v)]
        ax.scatter(v, np.full(len(v), row), s=24, color=color, alpha=0.11, linewidths=0, rasterized=True)
    ax.plot(mean_peak, rows, color=DARK, lw=1.6, zorder=5)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(len(order), -1)
    # Use the same title coordinates for both members of each paired panel so
    # Visible/Cue on aligns horizontally with Occluded/Cue off.
    ax.set_title(title, loc="center", y=1.02, pad=4)
    ax.set_xlabel("Normalized peak time", fontsize=9.5, labelpad=2)
    ax.set_ylabel("Ordered units" if show_ylabel else "")
    clean_axis(ax)


def plot_reliability_system_panel(
    ax: plt.Axes,
    *,
    bio_values: np.ndarray,
    seed_df: pd.DataFrame,
    epoch: str,
    bio_color: str,
) -> None:
    metric = f"{epoch}_split_half_tau_median"
    snn_colors = SNN_DARK if epoch == "visible" else SNN_LIGHT

    # macaque column
    bio_values = np.asarray(bio_values, dtype=float)
    bio_values = bio_values[np.isfinite(bio_values)]
    x_bio = 0.0
    ax.scatter(
        np.full(len(bio_values), x_bio) + jitter(len(bio_values), 0.06, seed=1),
        bio_values,
        s=60,
        color=bio_color,
        alpha=0.45,
        edgecolors="none",
        zorder=3,
    )
    draw_summary(ax, x_bio, bio_values, bio_color, seed=11)

    # all three SNN groups in one system column
    x_sys = 1.0
    offsets = {"Raw": -0.14, "Plasticity_only": 0.0, "Trajectory_trained": 0.14}
    for cond_i, condition in enumerate(CONDITIONS):
        vals = seed_df.loc[seed_df["condition"] == condition, metric].to_numpy(float)
        vals = vals[np.isfinite(vals)]
        x = x_sys + offsets[condition]
        ax.scatter(
            np.full(len(vals), x) + jitter(len(vals), 0.04, seed=10 + cond_i),
            vals,
            s=60,
            color=snn_colors[condition],
            alpha=0.65,
            edgecolors="white",
            linewidths=0.25,
            zorder=4,
        )
        draw_summary(ax, x, vals, snn_colors[condition], seed=20 + cond_i)

    ax.axhline(0.8, color=LIGHT, ls="--", lw=1)
    ax.set_ylim(0, 1.03)
    ax.set_xlim(-0.35, 1.35)
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["Macaque", "SNN"])
    ax.set_ylabel("Split-half Kendall $\\tau$")
    clean_axis(ax)


def plot_reliability_panel(
    ax: plt.Axes,
    *,
    bio: np.lib.npyio.NpzFile,
    seed_df: pd.DataFrame,
) -> None:
    """Compare visible/cue-on and occluded/cue-off reliability in one panel."""
    epoch_offsets = {"visible": -0.07, "occluded": 0.07}
    bio_colors = {"visible": BIO_VISIBLE, "occluded": BIO_OCCLUDED}
    for epoch_i, epoch in enumerate(["visible", "occluded"]):
        values = np.asarray(bio[f"split_taus_{epoch}"], dtype=float)
        values = values[np.isfinite(values)]
        x = epoch_offsets[epoch]
        color = bio_colors[epoch]
        ax.scatter(
            np.full(len(values), x) + jitter(len(values), 0.035, seed=1 + epoch_i),
            values, s=58, color=color, alpha=0.48, edgecolors="none", zorder=3,
        )
        draw_summary(ax, x, values, color, seed=11 + epoch_i)

    condition_offsets = {"Raw": -0.19, "Plasticity_only": 0.0, "Trajectory_trained": 0.19}
    for epoch_i, epoch in enumerate(["visible", "occluded"]):
        palette = SNN_DARK if epoch == "visible" else SNN_LIGHT
        metric = f"{epoch}_split_half_tau_median"
        for cond_i, condition in enumerate(CONDITIONS):
            values = seed_df.loc[seed_df["condition"] == condition, metric].to_numpy(float)
            values = values[np.isfinite(values)]
            x = 1.0 + condition_offsets[condition] + epoch_offsets[epoch] * 0.55
            color = palette[condition]
            ax.scatter(
                np.full(len(values), x) + jitter(len(values), 0.025, seed=20 + 2 * cond_i + epoch_i),
                values, s=56, color=color, alpha=0.68, edgecolors="white",
                linewidths=0.25, zorder=4,
            )
            draw_summary(ax, x, values, color, seed=30 + 2 * cond_i + epoch_i)

    ax.axhline(0.8, color=LIGHT, ls="--", lw=1)
    ax.set_ylim(0, 1.03)
    ax.set_xlim(-0.32, 1.32)
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["Macaque", "SNNs"])
    ax.set_ylabel("Split-half Kendall $\\tau$")
    clean_axis(ax)


def _bio_transfer_values(bio: np.lib.npyio.NpzFile, source_epoch: str) -> Tuple[np.ndarray, np.ndarray]:
    source = bio["transfer_source"].astype(str)
    same = bio["transfer_same"].astype(float)
    cross = bio["transfer_cross"].astype(float)
    mask = source == source_epoch
    return same[mask], cross[mask]


def plot_transfer_system_panel(
    ax: plt.Axes,
    *,
    bio: np.lib.npyio.NpzFile,
    seed_df: pd.DataFrame,
    source_epoch: str,
    bio_color: str,
) -> None:
    same_bio, cross_bio = _bio_transfer_values(bio, source_epoch)
    same_col = f"{source_epoch}_same_epoch_cv_tau"
    cross_col = f"{source_epoch}_cross_epoch_cv_tau"
    snn_colors = SNN_DARK if source_epoch == "visible" else SNN_LIGHT

    # macaque same / other
    for x, vals, marker_fill in [(0.0, same_bio, True), (1.0, cross_bio, False)]:
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        ax.scatter(
            np.full(len(vals), x) + jitter(len(vals), 0.07, seed=int(100 * (x + 1))),
            vals,
            s=60,
            color=bio_color if marker_fill else "white",
            edgecolors=bio_color,
            linewidths=0.8,
            alpha=0.55 if marker_fill else 0.9,
            zorder=4,
        )
        draw_summary(ax, x, vals, bio_color, seed=int(200 * (x + 1)), marker="D" if marker_fill else "s")

    # SNN same / other, with all three conditions inside each system class
    offsets = {"Raw": -0.16, "Plasticity_only": 0.0, "Trajectory_trained": 0.16}
    for condition in CONDITIONS:
        for x_center, col, filled in [(2.0, same_col, True), (3.0, cross_col, False)]:
            vals = seed_df.loc[seed_df["condition"] == condition, col].to_numpy(float)
            vals = vals[np.isfinite(vals)]
            x = x_center + offsets[condition]
            ax.scatter(
                np.full(len(vals), x) + jitter(len(vals), 0.035, seed=300 + len(vals)),
                vals,
                s=56,
                color=snn_colors[condition] if filled else "white",
                edgecolors=snn_colors[condition],
                linewidths=0.85,
                alpha=0.72 if filled else 0.95,
                zorder=5,
            )
            draw_summary(ax, x, vals, snn_colors[condition], seed=400 + int(x_center * 10), marker="D" if filled else "s")

    ax.axhline(0, color=LIGHT, lw=1.0)
    ax.set_xlim(-0.45, 3.45)
    ax.set_xticks([0.0, 1.0, 2.0, 3.0])
    ax.set_xticklabels(["Macaque\nsame", "Macaque\nother", "SNN\nsame", "SNN\nother"])
    ax.set_ylabel("Held-out order-fit Kendall $\\tau$")
    clean_axis(ax)


def plot_condition_specificity_panel(
    ax: plt.Axes,
    *,
    bio: np.lib.npyio.NpzFile,
    seed_df: pd.DataFrame,
) -> None:
    """Show same- versus cross-condition fits for both source epochs."""
    epoch_offsets = {"visible": -0.07, "occluded": 0.07}
    bio_colors = {"visible": BIO_VISIBLE, "occluded": BIO_OCCLUDED}
    condition_offsets = {"Raw": -0.19, "Plasticity_only": 0.0, "Trajectory_trained": 0.19}

    for epoch_i, epoch in enumerate(["visible", "occluded"]):
        same_bio, cross_bio = _bio_transfer_values(bio, epoch)
        color = bio_colors[epoch]
        for base_x, values, filled in [(0.0, same_bio, True), (1.0, cross_bio, False)]:
            values = np.asarray(values, dtype=float)
            values = values[np.isfinite(values)]
            x = base_x + epoch_offsets[epoch]
            ax.scatter(
                np.full(len(values), x) + jitter(len(values), 0.035, seed=100 + epoch_i + int(base_x)),
                values, s=56, color=color if filled else "white", edgecolors=color,
                linewidths=0.8, alpha=0.58 if filled else 0.9, zorder=4,
            )
            draw_summary(ax, x, values, color, seed=120 + epoch_i + int(base_x), marker="D" if filled else "s")

        palette = SNN_DARK if epoch == "visible" else SNN_LIGHT
        for cond_i, condition in enumerate(CONDITIONS):
            for base_x, suffix, filled in [(2.0, "same_epoch_cv_tau", True), (3.0, "cross_epoch_cv_tau", False)]:
                values = seed_df.loc[
                    seed_df["condition"] == condition, f"{epoch}_{suffix}"
                ].to_numpy(float)
                values = values[np.isfinite(values)]
                x = base_x + condition_offsets[condition] + epoch_offsets[epoch] * 0.55
                color = palette[condition]
                ax.scatter(
                    np.full(len(values), x) + jitter(len(values), 0.022, seed=150 + cond_i + epoch_i),
                    values, s=54, color=color if filled else "white", edgecolors=color,
                    linewidths=0.8, alpha=0.7 if filled else 0.95, zorder=5,
                )
                draw_summary(ax, x, values, color, seed=180 + cond_i + epoch_i, marker="D" if filled else "s")

    ax.axhline(0, color=LIGHT, lw=1.0)
    ax.set_xlim(-0.35, 3.35)
    ax.set_xticks([0.0, 1.0, 2.0, 3.0])
    ax.set_xticklabels(
        ["Macaque\nsame", "Macaque\nother", "SNNs\nsame", "SNNs\nother"],
        fontsize=8.5,
    )
    ax.set_ylabel("Held-out order-fit Kendall $\\tau$")
    clean_axis(ax)


def plot_decoder(ax: plt.Axes, summary: pd.DataFrame) -> None:
    dims = ["x0", "y0", "dx", "dy", "target_y"]
    labels = ["$x_0$", "$y_0$", "$d_x$", "$d_y$", "$y_{target}$"]
    x = np.arange(len(dims))
    for offset, epoch, color in [(-0.12, "visible", DECODER_VISIBLE), (0.12, "occluded", DECODER_OCCLUDED)]:
        sub = summary[(summary["epoch"] == epoch) & (summary["dimension"].isin(dims))].set_index("dimension")
        for idx, dim in enumerate(dims):
            row = sub.loc[dim]
            y = float(row["pearson_r"])
            lo = float(row["ci_low"])
            hi = float(row["ci_high"])
            ax.errorbar(
                x[idx] + offset,
                y,
                yerr=[[y - lo], [hi - y]],
                fmt="o",
                color=color,
                markeredgecolor="white",
                markeredgewidth=0.7,
                capsize=2.8,
                markersize=10,
                lw=1.4,
                label=epoch.capitalize() if idx == 0 else None,
                zorder=5,
            )
    ax.axhline(0, color=LIGHT, lw=1.0)
    ax.set_ylim(-0.08, 1.03)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Held-out Pearson $r$")
    ax.legend(frameon=False, loc="lower right")
    clean_axis(ax)


def make_main_figure(
    out: Path,
    bio: np.lib.npyio.NpzFile,
    snn_rep: np.lib.npyio.NpzFile,
    seed_df: pd.DataFrame,
    decode_summary: pd.DataFrame,
) -> None:
    # A compact landscape layout: A/B are slightly wider, C/D have more room,
    # and the large inter-panel gaps from the previous version are removed.
    fig = plt.figure(figsize=(18.2, 5.15))
    grid = fig.add_gridspec(
        1, 5,
        left=0.045, right=0.985, bottom=0.18, top=0.76,
        width_ratios=[4.8, 4.8, 3.25, 3.65, 4.85],
        wspace=0.48,
    )

    # A: macaque example orders
    subA = grid[0, 0].subgridspec(1, 2, wspace=0.22)
    ax_a1 = fig.add_subplot(subA[0, 0])
    ax_a2 = fig.add_subplot(subA[0, 1])
    plot_order_cloud(ax_a1, bio["peak_tau_visible"], bio["order_visible"], title="Visible", color=BIO_VISIBLE, show_ylabel=True)
    plot_order_cloud(ax_a2, bio["peak_tau_occluded"], bio["order_occluded"], title="Occluded", color=BIO_OCCLUDED, show_ylabel=False)
    label_panel(fig, [ax_a1, ax_a2], "A", "Macaque")

    # B: representative trained SNN orders
    subB = grid[0, 1].subgridspec(1, 2, wspace=0.22)
    ax_b1 = fig.add_subplot(subB[0, 0])
    ax_b2 = fig.add_subplot(subB[0, 1])
    plot_order_cloud(ax_b1, snn_rep["peak_tau_visible"], snn_rep["order_visible"], title="Cue on", color=SNN_DARK["Trajectory_trained"], show_ylabel=True)
    plot_order_cloud(ax_b2, snn_rep["peak_tau_occluded"], snn_rep["order_occluded"], title="Cue off", color=SNN_LIGHT["Trajectory_trained"], show_ylabel=False)
    label_panel(fig, [ax_b1, ax_b2], "B", "Trajectory-trained SNN")

    # C: reliability across systems and activity types
    ax_c = fig.add_subplot(grid[0, 2])
    plot_reliability_panel(ax_c, bio=bio, seed_df=seed_df)
    label_panel(fig, [ax_c], "C", "Reliable firing orders")

    # D: merged same- versus cross-condition fits for both activity types
    ax_d = fig.add_subplot(grid[0, 3])
    plot_condition_specificity_panel(ax_d, bio=bio, seed_df=seed_df)
    label_panel(fig, [ax_d], "D", "Condition specificity")

    # E: macaque order decoding.
    ax_e = fig.add_subplot(grid[0, 4])
    plot_decoder(ax_e, decode_summary)
    label_panel(fig, [ax_e], "E", "Macaque Order Decoding")

    # Figure-level keys: SNN training group and activity-type shade.
    handles = []
    labels = []
    handles.append(
        plt.Line2D([0], [0], marker="o", linestyle="", color=BIO_VISIBLE, markersize=9)
    )
    labels.append("Macaque")
    for condition in CONDITIONS:
        h = plt.Line2D([0], [0], marker="o", linestyle="", color=SNN_DARK[condition], markersize=7)
        handles.append(h)
        labels.append(CONDITION_LABELS[condition])
    handles.extend(
        [
            plt.Line2D([0], [0], marker="o", linestyle="", markerfacecolor=DARK,
                       markeredgecolor=DARK, markersize=7),
            plt.Line2D([0], [0], marker="o", linestyle="", markerfacecolor="#BDBDBD",
                       markeredgecolor="#BDBDBD", markersize=7),
        ]
    )
    labels.extend(["Visible / cue on", "Occluded / cue off"])
    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="upper center",
        ncol=6,
        bbox_to_anchor=(0.5, 0.995),
        columnspacing=1.35,
        handletextpad=0.45,
    )

    fig.savefig(out / "figS_biological_alignment.pdf", bbox_inches="tight")
    fig.savefig(out / "figS_biological_alignment.png", dpi=320, bbox_inches="tight")
    plt.close(fig)


def make_supplementary_figures(out: Path, snn_dir: Path, group_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(8.7, 10.5), constrained_layout=True)
    for row, condition in enumerate(CONDITIONS):
        path = snn_dir / f"snn_representative_{condition.lower()}.npz"
        if not path.exists():
            for col in [0, 1]:
                axes[row, col].text(0.5, 0.5, "No representative", ha="center", va="center")
                axes[row, col].set_axis_off()
            continue
        rep = np.load(path, allow_pickle=False)
        plot_order_cloud(axes[row, 0], rep["peak_tau_visible"], rep["order_visible"], title=f"{CONDITION_LABELS[condition]}: cue on", color=SNN_DARK[condition], show_ylabel=True)
        plot_order_cloud(axes[row, 1], rep["peak_tau_occluded"], rep["order_occluded"], title=f"{CONDITION_LABELS[condition]}: cue off", color=SNN_LIGHT[condition], show_ylabel=False)
    fig.savefig(out / "figS_representative_orders_all_conditions.pdf", bbox_inches="tight")
    fig.savefig(out / "figS_representative_orders_all_conditions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make the biological-alignment figure")
    parser.add_argument("--bio-dir", required=True)
    parser.add_argument("--snn-dir", required=True)
    parser.add_argument("--decoder-dir", required=True)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    bio_dir = Path(args.bio_dir)
    snn_dir = Path(args.snn_dir)
    decoder_dir = Path(args.decoder_dir)
    out = ensure_dir(args.outdir)

    bio = np.load(bio_dir / "bio_peak_order_results.npz", allow_pickle=False)
    snn_rep = np.load(snn_dir / "snn_representative_trajectory_trained.npz", allow_pickle=False)
    seed_df = pd.read_csv(snn_dir / "snn_summary_by_training_seed.csv")
    group_df = pd.read_csv(snn_dir / "snn_summary_by_network_prefix.csv")
    decode_summary = pd.read_csv(decoder_dir / "bio_decoding_summary.csv")

    make_main_figure(out, bio, snn_rep, seed_df, decode_summary)
    make_supplementary_figures(out, snn_dir, group_df)
    print(f"[SAVED] {out}")


if __name__ == "__main__":
    main()
