"""Create a compact publication-style PCA/FV panel with paired seed trajectories."""
from __future__ import annotations

from pathlib import Path
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Shared AAAI-style palette and typography.
FIGSIZE = (4.0, 2.0)
FONT_SIZE = 9.5
AXES_LABEL_SIZE = 10.5
TICK_LABEL_SIZE = 9.2
AXES_LINEWIDTH = 1.0
PANEL_LABEL_SIZE = 12
P_VALUE_SIZE = 9.0
POINT_SIZE = 18
PAIR_LINE_WIDTH = 0.7
PAIR_LINE_ALPHA = 0.22
SUMMARY_MARKER_SIZE = 5.6
SUMMARY_LINE_WIDTH = 1.2
SUMMARY_CAPSIZE = 3.0

COLORS = {
    "Raw": "#9A9A9A",
    "Plasticity_only": "#1E88D1",
    "Trajectory_trained": "#F2A900",
}
PAIR_LINE_COLOR = "#BFBFBF"
GRID_COLOR = "#D9D9D9"

plt.rcParams.update({
    "font.size": FONT_SIZE,
    "axes.labelsize": AXES_LABEL_SIZE,
    "xtick.labelsize": TICK_LABEL_SIZE,
    "ytick.labelsize": TICK_LABEL_SIZE,
    "axes.linewidth": AXES_LINEWIDTH,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


DEFAULT_EXPERIMENTS = "Raw,Plasticity_only,Trajectory_trained"
DISPLAY_NAMES = {
    "Raw": "Raw",
    "Plasticity_only": "Plasticity only",
    "Trajectory_trained": "Trajectory trained",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=str, default=str(Path(__file__).resolve().parents[2] / "results"))
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--metrics", type=str, default=None)
    parser.add_argument("--pairwise", type=str, default=None)
    parser.add_argument("--exp-names", type=str, default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--out-stem", type=str, default="pca_fv_panel")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def format_p(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 1e-4:
        return r"$p<10^{-4}$"
    return rf"$p={p:.3f}$"


def add_bracket(ax, x1: float, x2: float, y: float, h: float, text: str, fontsize: float = P_VALUE_SIZE) -> None:
    ax.plot(
        [x1, x1, x2, x2],
        [y, y + h, y + h, y],
        color="black",
        lw=0.9,
        clip_on=False,
        zorder=6,
    )
    ax.text(
        (x1 + x2) / 2,
        y + h,
        text,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        color="black",
        zorder=7,
    )


def add_panel_label(
    fig,
    ax,
    label: str,
    x_offset: float = 0.035,
    y_offset: float = 0.018,
    fontsize: float = 12,
) -> None:
    """Place a panel letter outside the upper-left corner of an axis."""
    pos = ax.get_position()
    fig.text(
        pos.x0 - x_offset,
        pos.y1 + y_offset,
        label,
        ha="right",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold",
        clip_on=False,
    )


def main() -> None:
    args = parse_args()
    if args.output_dir is None:
        args.output_dir = os.path.join(args.results_root, "dynamics")
    if args.metrics is None:
        args.metrics = os.path.join(args.output_dir, "pca_metrics.csv")
    if args.pairwise is None:
        args.pairwise = os.path.join(args.output_dir, "pca_pairwise.csv")
    os.makedirs(args.output_dir, exist_ok=True)

    exp_names = [x.strip() for x in args.exp_names.split(",") if x.strip()]
    df = pd.read_csv(args.metrics)
    value_col = "fv" if "fv" in df.columns else "fv_mean"
    pivot = df.pivot_table(index="seed", columns="exp_name", values=value_col, aggfunc="first")
    missing = [name for name in exp_names if name not in pivot.columns]
    if missing:
        raise RuntimeError(f"Missing conditions in metrics: {missing}")
    paired = pivot[exp_names].dropna().sort_index()
    if paired.empty:
        raise RuntimeError("No complete paired seeds.")

    pairwise = pd.read_csv(args.pairwise) if os.path.exists(args.pairwise) else pd.DataFrame()

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.set_box_aspect(0.5)

    x = np.arange(len(exp_names), dtype=float)
    # Exact x positions preserve the pairing; light lines show every realization.
    for _, row in paired.iterrows():
        y = row[exp_names].to_numpy(dtype=float)
        ax.plot(x, y, color=PAIR_LINE_COLOR, alpha=PAIR_LINE_ALPHA, lw=PAIR_LINE_WIDTH, zorder=1)

    rng = np.random.default_rng(20260715)
    for idx, name in enumerate(exp_names):
        vals = paired[name].to_numpy(dtype=float)
        jitter = rng.uniform(-0.055, 0.055, size=len(vals))
        ax.scatter(
            np.full(len(vals), idx) + jitter,
            vals,
            s=POINT_SIZE,
            color=COLORS.get(name, "#666666"),
            edgecolors="none",
            linewidths=0,
            alpha=0.88,
            zorder=3,
        )

        median = float(np.median(vals))
        rng_boot = np.random.default_rng(1000 + idx)
        boot_idx = rng_boot.integers(0, len(vals), size=(10000, len(vals)))
        boot_median = np.median(vals[boot_idx], axis=1)
        ci_low, ci_high = np.quantile(boot_median, [0.025, 0.975])
        ax.errorbar(
            idx,
            median,
            yerr=[[median - ci_low], [ci_high - median]],
            fmt="D",
            markersize=SUMMARY_MARKER_SIZE,
            markerfacecolor=COLORS.get(name, "#666666"),
            markeredgecolor="black",
            markeredgewidth=0.8,
            ecolor="black",
            elinewidth=SUMMARY_LINE_WIDTH,
            capsize=SUMMARY_CAPSIZE,
            zorder=5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY_NAMES.get(name, name) for name in exp_names], fontsize=TICK_LABEL_SIZE)
    ax.set_ylabel("FV", fontsize=AXES_LABEL_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE, width=1.0, length=3.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.7, alpha=0.75)
    ax.set_axisbelow(True)

    values = paired.to_numpy(dtype=float)
    y_min = min(0.0, float(np.nanmin(values)) - 0.04 * np.ptp(values))
    y_max_data = float(np.nanmax(values))
    spread = max(float(np.ptp(values)), 0.05)
    bracket_base = y_max_data + 0.06 * spread
    bracket_step = 0.13 * spread

    primary_rows = pairwise[pairwise.get("family", pd.Series(dtype=str)) == "primary"] if not pairwise.empty else pd.DataFrame()
    comparisons = [
        ("Trajectory_trained", "Plasticity_only"),
        ("Trajectory_trained", "Raw"),
    ]
    level = 0
    for a_name, b_name in comparisons:
        if a_name not in exp_names or b_name not in exp_names:
            continue
        p = np.nan
        if not primary_rows.empty:
            match = primary_rows[(primary_rows["condition_a"] == a_name) & (primary_rows["condition_b"] == b_name)]
            if not match.empty:
                p = float(match.iloc[0]["p_holm"])
        add_bracket(
            ax,
            exp_names.index(b_name),
            exp_names.index(a_name),
            bracket_base + level * bracket_step,
            0.025 * spread,
            format_p(p),
        )
        level += 1

    ax.set_ylim(y_min, 1.0)

    fig.subplots_adjust(left=0.18, right=0.96, bottom=0.23, top=0.86)
    add_panel_label(fig, ax, "A", x_offset=0.040, y_offset=0.056, fontsize=PANEL_LABEL_SIZE)
    pdf_path = os.path.join(args.output_dir, f"{args.out_stem}.pdf")
    png_path = os.path.join(args.output_dir, f"{args.out_stem}.png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] Saved {pdf_path}")
    print(f"[DONE] Saved {png_path}")


if __name__ == "__main__":
    main()
