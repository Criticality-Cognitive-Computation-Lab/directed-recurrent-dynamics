"""Create the supplementary spontaneous replay figures.

Figure 1 compares ordered replay-event rates across Raw, Plasticity-only, and
Trajectory-trained networks using paired seed-level observations.
Figure 2 shows the three strongest Trajectory-trained replay events from
distinct seeds as alternating evoked-template and spontaneous-replay heatmaps
(six vertical panels).
"""
from __future__ import annotations

from pathlib import Path
import argparse
import os
from typing import Dict, List, Tuple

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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2] / "results"))
    p.add_argument("--output-dir", default=None)
    p.add_argument("--metrics", default=None)
    p.add_argument("--pairwise-stats", default=None)
    p.add_argument("--strongest-events", default=None)
    p.add_argument("--exp-names", default=DEFAULT_EXPERIMENTS)
    p.add_argument("--condition", default="Trajectory_trained")
    p.add_argument("--metric", default="ordered_event_rate_hz")
    p.add_argument("--n-examples", type=int, default=3)
    p.add_argument("--rate-out-stem", default="sequence_event_rate")
    p.add_argument("--examples-out-stem", default="trajectory_trained_replay_examples")
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--analysis-seed", type=int, default=20260715)
    p.add_argument("--dpi", type=int, default=300)
    return p.parse_args()


def row_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo = np.min(x, axis=1, keepdims=True)
    hi = np.max(x, axis=1, keepdims=True)
    return (x - lo) / np.maximum(hi - lo, 1e-12)


def crop_evoked_sequence(x: np.ndarray, margin_fraction: float = 0.08) -> np.ndarray:
    """Crop the evoked template around the range containing unit peak times."""
    x = np.asarray(x)
    peaks = np.argmax(x, axis=1)
    n_time = x.shape[1]
    margin = max(2, int(round(margin_fraction * n_time)))
    start = max(0, int(np.percentile(peaks, 1)) - margin)
    stop = min(n_time, int(np.percentile(peaks, 99)) + margin + 1)
    if stop - start < 5:
        return x
    return x[:, start:stop]


def order_preserving_unit_indices(template: np.ndarray, replay: np.ndarray) -> np.ndarray:
    """Find the largest unit subset whose replay peak order preserves evoked order."""
    template = np.asarray(template)
    replay = np.asarray(replay)
    if template.shape[0] != replay.shape[0]:
        raise ValueError(f"Template/replay unit mismatch: {template.shape} vs {replay.shape}")

    active = (np.max(template, axis=1) > 0) & (np.max(replay, axis=1) > 0)
    candidates = np.flatnonzero(active)
    if candidates.size == 0:
        return np.arange(template.shape[0], dtype=int)

    evoked_peaks = np.argmax(template[candidates], axis=1)
    replay_peaks = np.argmax(replay[candidates], axis=1)
    evoked_order = np.argsort(evoked_peaks, kind="stable")
    ordered_candidates = candidates[evoked_order]
    ordered_replay_peaks = replay_peaks[evoked_order]

    n = ordered_replay_peaks.size
    lengths = np.ones(n, dtype=int)
    previous = np.full(n, -1, dtype=int)
    for i in range(n):
        valid_prev = np.flatnonzero(ordered_replay_peaks[:i] <= ordered_replay_peaks[i])
        if valid_prev.size == 0:
            continue
        best_prev = valid_prev[np.argmax(lengths[valid_prev])]
        if lengths[best_prev] + 1 > lengths[i]:
            lengths[i] = lengths[best_prev] + 1
            previous[i] = best_prev

    cursor = int(np.argmax(lengths))
    keep_positions = []
    while cursor >= 0:
        keep_positions.append(cursor)
        cursor = int(previous[cursor])
    keep_positions = keep_positions[::-1]
    return ordered_candidates[np.asarray(keep_positions, dtype=int)]


def bootstrap_median_ci(values: np.ndarray, n_boot: int, rng: np.random.Generator) -> Tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan, np.nan
    median = float(np.median(values))
    if values.size == 1:
        return median, median, median
    samples = rng.choice(values, size=(n_boot, values.size), replace=True)
    medians = np.median(samples, axis=1)
    low, high = np.percentile(medians, [2.5, 97.5])
    return median, float(low), float(high)


def _p_text(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 1e-4:
        return r"$p<10^{-4}$"
    return rf"$p={p:.3f}$"


def add_bracket(ax, x1: float, x2: float, y: float, height: float, text: str, fontsize: float = P_VALUE_SIZE) -> None:
    ax.plot(
        [x1, x1, x2, x2],
        [y, y + height, y + height, y],
        color="black",
        linewidth=0.9,
        clip_on=False,
        zorder=6,
    )
    ax.text(
        (x1 + x2) / 2,
        y + height,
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


def load_pairwise_pvalues(path: str | None) -> Dict[Tuple[str, str], float]:
    if path is None or not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    p_col = "p_holm" if "p_holm" in df.columns else "pvalue"
    out: Dict[Tuple[str, str], float] = {}
    for _, row in df.iterrows():
        out[(str(row["condition_a"]), str(row["condition_b"]))] = float(row[p_col])
    return out


def plot_event_rates(args: argparse.Namespace, metrics: pd.DataFrame) -> None:
    exp_names = [x.strip() for x in args.exp_names.split(",") if x.strip()]
    pivot = metrics.pivot_table(index="seed", columns="exp_name", values=args.metric, aggfunc="first")
    missing = [name for name in exp_names if name not in pivot.columns]
    if missing:
        raise RuntimeError(f"Missing event-rate conditions: {', '.join(missing)}")
    paired = pivot[exp_names].dropna().sort_index()
    if paired.empty:
        raise RuntimeError("No complete paired event-rate observations were found.")

    rng = np.random.default_rng(args.analysis_seed)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.set_box_aspect(0.5)
    x_positions = np.arange(len(exp_names), dtype=float)

    # Paired trajectories remain visible without dominating the group summary.
    for _, row in paired.iterrows():
        ax.plot(x_positions, row.to_numpy(dtype=float), color=PAIR_LINE_COLOR, alpha=PAIR_LINE_ALPHA, linewidth=PAIR_LINE_WIDTH, zorder=1)

    for x, name in zip(x_positions, exp_names):
        values = paired[name].to_numpy(dtype=float)
        jitter = rng.uniform(-0.055, 0.055, size=values.size)
        color = COLORS.get(name, "#666666")
        ax.scatter(
            np.full(values.size, x) + jitter,
            values,
            s=POINT_SIZE,
            color=color,
            edgecolors="none",
            linewidths=0,
            alpha=0.88,
            zorder=2,
        )
        median, low, high = bootstrap_median_ci(values, args.bootstrap, rng)
        ax.errorbar(
            x,
            median,
            yerr=np.array([[median - low], [high - median]]),
            fmt="D",
            markersize=SUMMARY_MARKER_SIZE,
            capsize=SUMMARY_CAPSIZE,
            linewidth=SUMMARY_LINE_WIDTH,
            color="black",
            ecolor="black",
            markerfacecolor=color,
            markeredgecolor="black",
            markeredgewidth=0.8,
            zorder=4,
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels([DISPLAY_NAMES.get(name, name.replace("_", " ")) for name in exp_names], fontsize=TICK_LABEL_SIZE)
    ylabel = "Replay (Hz)" if args.metric == "ordered_event_rate_hz" else args.metric.replace("_", " ")
    ax.set_ylabel(ylabel, fontsize=AXES_LABEL_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE, width=1.0, length=3.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)

    finite = paired.to_numpy(dtype=float)
    ymin = float(np.nanmin(finite))
    ymax = float(np.nanmax(finite))
    span = max(ymax - ymin, max(abs(ymax), 1.0) * 0.08)
    pvalues = load_pairwise_pvalues(args.pairwise_stats)
    brackets = [
        ("Trajectory_trained", "Plasticity_only"),
        ("Trajectory_trained", "Raw"),
    ]
    base = ymax + 0.09 * span
    step = 0.16 * span
    for level, (a, b) in enumerate(brackets):
        if a in exp_names and b in exp_names:
            p = pvalues.get((a, b), np.nan)
            y = base + level * step
            if (a, b) == ("Trajectory_trained", "Raw"):
                y = base + 0.72 * step
            add_bracket(
                ax,
                exp_names.index(b),
                exp_names.index(a),
                y,
                0.035 * span,
                _p_text(p),
            )
    ax.set_ylim(bottom=max(0.0, ymin - 0.08 * span), top=35.0)
    fig.subplots_adjust(left=0.18, right=0.96, bottom=0.23, top=0.86)
    add_panel_label(fig, ax, "B", x_offset=0.040, y_offset=0.016, fontsize=PANEL_LABEL_SIZE)

    for suffix in ("pdf", "png"):
        path = os.path.join(args.output_dir, f"{args.rate_out_stem}.{suffix}")
        fig.savefig(path, dpi=args.dpi if suffix == "png" else None, bbox_inches="tight")
        print(f"[DONE] Saved {path}")
    plt.close(fig)


def choose_strongest_examples(
    payload: List[Dict],
    condition: str,
    n_examples: int,
) -> Tuple[List[Dict], pd.DataFrame]:
    """Select the strongest significant replay from distinct seeds.

    Replay strength is defined as Kendall's tau multiplied by active-unit
    coverage, combining sequence fidelity with population participation.
    FDR-adjusted significance is used as a final tie breaker. The event-analysis
    stage stores one strongest event
    per seed, so the selected examples necessarily come from independent
    initial-state realizations.
    """
    eligible = [item for item in payload if item["exp_name"] == condition]
    if not eligible:
        raise RuntimeError(f"No significant replay events are available for {condition}.")

    eligible = sorted(
        eligible,
        key=lambda item: (
            float(item.get("replay_strength", float(item["tau"]) * float(item["coverage"]))),
            float(item["tau"]),
            -float(item.get("shuffle_q", 1.0)),
        ),
        reverse=True,
    )
    items = eligible[:n_examples]
    selection = pd.DataFrame(
        [
            {
                "rank": rank,
                "seed": int(item["seed"]),
                "replay_strength": float(item.get("replay_strength", float(item["tau"]) * float(item["coverage"]))),
                "tau": float(item["tau"]),
                "coverage": float(item["coverage"]),
                "shuffle_q": float(item.get("shuffle_q", np.nan)),
                "trial": int(item.get("trial", -1)),
                "start_bin": int(item.get("start_bin", -1)),
                "stop_bin": int(item.get("stop_bin", -1)),
            }
            for rank, item in enumerate(items, start=1)
        ]
    )
    return items, selection

def plot_strongest_events(args: argparse.Namespace) -> None:
    payload_npz = np.load(args.strongest_events, allow_pickle=True)
    payload = payload_npz["data"].tolist()
    items, selection = choose_strongest_examples(
        payload,
        condition=args.condition,
        n_examples=args.n_examples,
    )
    if len(items) < args.n_examples:
        raise RuntimeError(
            f"Requested {args.n_examples} examples, found only {len(items)} for {args.condition}."
        )

    selection_path = os.path.join(args.output_dir, "trajectory_trained_top_replay_selection.csv")
    selection.to_csv(selection_path, index=False)
    print(f"[DONE] Saved {selection_path}")

    n_columns = 2 * len(items)
    fig, axes = plt.subplots(
        1,
        n_columns,
        figsize=(1.35 * n_columns, 4.0),
        gridspec_kw={"wspace": 0.10},
        squeeze=False,
    )
    axes = axes.ravel()

    for example_idx, item in enumerate(items):
        keep_units = order_preserving_unit_indices(item["template_heatmap"], item["event_heatmap"])
        evoked = row_normalize(crop_evoked_sequence(item["template_heatmap"][keep_units]))
        replay = row_normalize(item["event_heatmap"][keep_units])
        bin_ms = float(item["bin_ms"])
        pair = ((evoked, "Evoked"), (replay, "Replay"))

        for local_idx, (matrix, title) in enumerate(pair):
            ax_idx = 2 * example_idx + local_idx
            ax = axes[ax_idx]
            ax.imshow(matrix, aspect="auto", interpolation="nearest", origin="upper", cmap="magma", vmin=0, vmax=1)
            ax.set_title(title, fontsize=9, pad=5)
            ax.set_yticks([])
            ticks = np.array([0, max(0, matrix.shape[1] - 1)], dtype=float)
            ax.set_xticks(ticks)
            ax.set_xticklabels(["0", f"{ticks[-1] * bin_ms:.0f}"], fontsize=7)
            ax.tick_params(length=2, pad=1)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

            if ax_idx == 0:
                ax.set_ylabel("Order-preserving units", fontsize=9)
            if local_idx == 1:
                ax.text(
                    0.97,
                    0.02,
                    rf"$\tau={float(item['tau']):.2f}$",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    color="white",
                    fontsize=8,
                    bbox=dict(facecolor="black", alpha=0.35, edgecolor="none", pad=1.5),
                )

        left = axes[2 * example_idx].get_position().x0
        right = axes[2 * example_idx + 1].get_position().x1
        fig.text(
            (left + right) / 2,
            0.96,
            f"Top replay {example_idx + 1}  -  seed {int(item['seed'])}  -  n={keep_units.size}",
            ha="center",
            va="top",
            fontsize=10,
        )

    fig.supxlabel("Time within epoch (ms)", fontsize=9, y=0.04)
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.14, top=0.84, wspace=0.10)

    for suffix in ("pdf", "png"):
        path = os.path.join(args.output_dir, f"{args.examples_out_stem}.{suffix}")
        fig.savefig(path, dpi=args.dpi if suffix == "png" else None, bbox_inches="tight")
        print(f"[DONE] Saved {path}")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.output_dir is None:
        args.output_dir = os.path.join(args.results_root, "sequence_events")
    if args.metrics is None:
        args.metrics = os.path.join(args.output_dir, "sequence_event_metrics.csv")
    if args.pairwise_stats is None:
        args.pairwise_stats = os.path.join(args.output_dir, f"{args.metric}_pairwise.csv")
    if args.strongest_events is None:
        args.strongest_events = os.path.join(args.output_dir, "strongest_sequence_events.npz")
    os.makedirs(args.output_dir, exist_ok=True)

    metrics = pd.read_csv(args.metrics)
    plot_event_rates(args, metrics)
    plot_strongest_events(args)


if __name__ == "__main__":
    main()
