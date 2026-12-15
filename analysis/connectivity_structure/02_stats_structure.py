#!/usr/bin/env python3
"""Paired nonparametric statistics and manuscript-ready values for structural analysis."""
from __future__ import annotations

from pathlib import Path
import argparse
import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats


METRICS = {
    "forward_change_uS": "Forward change",
    "reverse_change_uS": "Reverse change",
    "off_path_change_uS": "Direction-balanced off-trajectory change",
    "direction_alignment": "Direction alignment",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2] / "results"))
    p.add_argument("--output-dir", default=None)
    p.add_argument("--metrics", default=None)
    p.add_argument("--trained-condition", default="Trajectory_trained")
    p.add_argument("--control-condition", default="Plasticity_only")
    p.add_argument("--bootstrap", type=int, default=20000)
    p.add_argument("--bootstrap-seed", type=int, default=20260715)
    return p.parse_args()


def holm_adjust(pvalues: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(pvalues), dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        candidate = min(1.0, (m - rank) * p[idx])
        running = max(running, candidate)
        adjusted[idx] = running
    return adjusted


def safe_wilcoxon(x: np.ndarray, y: np.ndarray, alternative: str = "two-sided") -> Tuple[float, float, int]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(x) == 0:
        return float("nan"), float("nan"), 0
    diff = x - y
    if np.allclose(diff, 0):
        return 0.0, 1.0, len(diff)
    result = stats.wilcoxon(x, y, alternative=alternative, zero_method="wilcox", method="auto")
    return float(result.statistic), float(result.pvalue), len(diff)


def rank_biserial_paired(x: np.ndarray, y: np.ndarray) -> float:
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    diff = diff[np.isfinite(diff) & (diff != 0)]
    if diff.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(diff), method="average")
    w_plus = float(ranks[diff > 0].sum())
    w_minus = float(ranks[diff < 0].sum())
    return (w_plus - w_minus) / (w_plus + w_minus)


def bootstrap_median_difference(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int,
    seed: int,
) -> Tuple[float, float, float]:
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    diff = diff[np.isfinite(diff)]
    if diff.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    medians = np.empty(n_boot, dtype=float)
    for start in range(0, n_boot, 2000):
        stop = min(start + 2000, n_boot)
        indices = rng.integers(0, diff.size, size=(stop - start, diff.size))
        medians[start:stop] = np.median(diff[indices], axis=1)
    estimate = float(np.median(diff))
    low, high = np.percentile(medians, [2.5, 97.5])
    return estimate, float(low), float(high)


def describe(values: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return {
        "n": int(values.size),
        "mean": float(np.mean(values)) if values.size else float("nan"),
        "sd": float(np.std(values, ddof=1)) if values.size > 1 else float("nan"),
        "median": float(np.median(values)) if values.size else float("nan"),
        "q25": float(np.percentile(values, 25)) if values.size else float("nan"),
        "q75": float(np.percentile(values, 75)) if values.size else float("nan"),
    }


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir or os.path.join(args.results_root, "structure_analysis"))
    metrics_path = Path(args.metrics or output_dir / "structure_metrics.csv")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(metrics_path)
    required_conditions = {args.trained_condition, args.control_condition}
    present = set(df["condition"].unique())
    missing = required_conditions - present
    if missing:
        raise RuntimeError(f"Missing conditions in {metrics_path}: {sorted(missing)}")

    pivot = df.pivot(index="seed", columns="condition")
    common_seeds = sorted(set(df.loc[df.condition == args.trained_condition, "seed"]) & set(
        df.loc[df.condition == args.control_condition, "seed"]
    ))
    if len(common_seeds) < 2:
        raise RuntimeError("At least two matched seeds are required")

    summary_rows: List[Dict] = []
    for condition in (args.control_condition, args.trained_condition):
        for metric, label in METRICS.items():
            vals = df.loc[df.condition == condition, metric].to_numpy(dtype=float)
            summary_rows.append({"condition": condition, "metric": metric, "label": label, **describe(vals)})
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "structure_summary.csv", index=False)

    test_rows: List[Dict] = []

    # Omnibus and pairwise comparisons among forward/reverse/off-path within trained networks.
    trained = df[df.condition == args.trained_condition].set_index("seed").loc[common_seeds]
    fwd = trained["forward_change_uS"].to_numpy(float)
    rev = trained["reverse_change_uS"].to_numpy(float)
    off = trained["off_path_change_uS"].to_numpy(float)
    friedman = stats.friedmanchisquare(fwd, rev, off)
    test_rows.append({
        "family": "trained_metric_omnibus",
        "comparison": "forward vs reverse vs off_path",
        "test": "Friedman",
        "statistic": float(friedman.statistic),
        "p_raw": float(friedman.pvalue),
        "p_holm": float(friedman.pvalue),
        "n": len(common_seeds),
        "median_difference": float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "rank_biserial": float("nan"),
        "n_positive": float("nan"),
    })

    within_pairs = [
        ("forward > reverse", fwd, rev),
        ("forward > off_path", fwd, off),
        ("reverse vs off_path", rev, off),
    ]
    within_temp = []
    for i, (name, x, y) in enumerate(within_pairs):
        stat, p, n = safe_wilcoxon(x, y, alternative="two-sided")
        estimate, low, high = bootstrap_median_difference(x, y, args.bootstrap, args.bootstrap_seed + i)
        within_temp.append({
            "family": "trained_metric_pairwise",
            "comparison": name,
            "test": "paired Wilcoxon, two-sided",
            "statistic": stat,
            "p_raw": p,
            "n": n,
            "median_difference": estimate,
            "ci_low": low,
            "ci_high": high,
            "rank_biserial": rank_biserial_paired(x, y),
            "n_positive": int(np.sum((x - y) > 0)),
        })
    adjusted = holm_adjust([row["p_raw"] for row in within_temp])
    for row, p_adj in zip(within_temp, adjusted):
        row["p_holm"] = float(p_adj)
        test_rows.append(row)

    # Selectivity of the trajectory-specific effect: (trained - plasticity-only) across metrics.
    trained_match = df[df.condition == args.trained_condition].set_index("seed").loc[common_seeds]
    control_match = df[df.condition == args.control_condition].set_index("seed").loc[common_seeds]
    contrast_fwd = trained_match["forward_change_uS"].to_numpy(float) - control_match["forward_change_uS"].to_numpy(float)
    contrast_rev = trained_match["reverse_change_uS"].to_numpy(float) - control_match["reverse_change_uS"].to_numpy(float)
    contrast_off = trained_match["off_path_change_uS"].to_numpy(float) - control_match["off_path_change_uS"].to_numpy(float)
    contrast_friedman = stats.friedmanchisquare(contrast_fwd, contrast_rev, contrast_off)
    test_rows.append({
        "family": "trajectory_specific_selectivity_omnibus",
        "comparison": "trained-control contrast: forward vs reverse vs off_path",
        "test": "Friedman",
        "statistic": float(contrast_friedman.statistic),
        "p_raw": float(contrast_friedman.pvalue),
        "p_holm": float(contrast_friedman.pvalue),
        "n": len(common_seeds),
        "median_difference": float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "rank_biserial": float("nan"),
        "n_positive": float("nan"),
    })
    contrast_pairs = [
        ("contrast forward vs reverse", contrast_fwd, contrast_rev),
        ("contrast forward vs off_path", contrast_fwd, contrast_off),
        ("contrast reverse vs off_path", contrast_rev, contrast_off),
    ]
    contrast_temp = []
    for i, (name, x, y) in enumerate(contrast_pairs):
        stat, p, n = safe_wilcoxon(x, y, alternative="two-sided")
        estimate, low, high = bootstrap_median_difference(x, y, args.bootstrap, args.bootstrap_seed + 50 + i)
        contrast_temp.append({
            "family": "trajectory_specific_selectivity",
            "comparison": name,
            "test": "paired Wilcoxon, two-sided",
            "statistic": stat,
            "p_raw": p,
            "n": n,
            "median_difference": estimate,
            "ci_low": low,
            "ci_high": high,
            "rank_biserial": rank_biserial_paired(x, y),
            "n_positive": int(np.sum((x - y) > 0)),
        })
    adjusted = holm_adjust([row["p_raw"] for row in contrast_temp])
    for row, p_adj in zip(contrast_temp, adjusted):
        row["p_holm"] = float(p_adj)
        test_rows.append(row)

    # Matched condition comparisons for every primary structural metric.
    condition_temp = []
    for i, metric in enumerate(METRICS):
        x = trained_match[metric].to_numpy(float)
        y = control_match[metric].to_numpy(float)
        stat, p, n = safe_wilcoxon(x, y, alternative="two-sided")
        estimate, low, high = bootstrap_median_difference(
            x, y, args.bootstrap, args.bootstrap_seed + 100 + i
        )
        condition_temp.append({
            "family": "trained_vs_plasticity_only",
            "comparison": f"{args.trained_condition} - {args.control_condition}: {metric}",
            "test": "paired Wilcoxon, two-sided",
            "statistic": stat,
            "p_raw": p,
            "n": n,
            "median_difference": estimate,
            "ci_low": low,
            "ci_high": high,
            "rank_biserial": rank_biserial_paired(x, y),
            "n_positive": int(np.sum((x - y) > 0)),
        })
    adjusted = holm_adjust([row["p_raw"] for row in condition_temp])
    for row, p_adj in zip(condition_temp, adjusted):
        row["p_holm"] = float(p_adj)
        test_rows.append(row)

    tests_df = pd.DataFrame(test_rows)
    tests_df.to_csv(output_dir / "structure_stats.csv", index=False)

    def condition_value(condition: str, metric: str, key: str = "median") -> float:
        row = summary_df[(summary_df.condition == condition) & (summary_df.metric == metric)].iloc[0]
        return float(row[key])

    forward_effect = tests_df[
        (tests_df.family == "trained_vs_plasticity_only")
        & tests_df.comparison.str.endswith("forward_change_uS")
    ].iloc[0]
    alignment_effect = tests_df[
        (tests_df.family == "trained_vs_plasticity_only")
        & tests_df.comparison.str.endswith("direction_alignment")
    ].iloc[0]

    macros = {
        "ForwardChangeTrained": f"{condition_value(args.trained_condition, 'forward_change_uS') * 1e3:.4f}~\\mathrm{{nS}}",
        "ReverseChangeTrained": f"{condition_value(args.trained_condition, 'reverse_change_uS') * 1e3:.4f}~\\mathrm{{nS}}",
        "OffPathChangeTrained": f"{condition_value(args.trained_condition, 'off_path_change_uS') * 1e3:.4f}~\\mathrm{{nS}}",
        "ForwardTrainingEffect": f"{float(forward_effect.median_difference) * 1e3:.4f}~\\mathrm{{nS}}",
        "ForwardTrainingEffectCI": (
            f"[{float(forward_effect.ci_low) * 1e3:.4f},~{float(forward_effect.ci_high) * 1e3:.4f}]~\\mathrm{{nS}}"
        ),
        "ForwardTrainingP": fmt_p(float(forward_effect.p_holm)),
        "ForwardTrainingPositiveSeeds": f"{int(forward_effect.n_positive)}/{int(forward_effect.n)}",
        "AlignmentTrained": f"{condition_value(args.trained_condition, 'direction_alignment'):.3f}",
        "AlignmentPlasticityOnly": f"{condition_value(args.control_condition, 'direction_alignment'):.3f}",
        "AlignmentEffect": f"{float(alignment_effect.median_difference):.3f}",
        "AlignmentEffectCI": f"[{float(alignment_effect.ci_low):.3f},~{float(alignment_effect.ci_high):.3f}]",
        "AlignmentP": fmt_p(float(alignment_effect.p_holm)),
    }
    with open(output_dir / "manuscript_values.tex", "w", encoding="utf-8") as f:
        for name, value in macros.items():
            f.write(f"\\newcommand{{\\{name}}}{{{value}}}\n")

    lines = [
        "STRUCTURAL CONNECTIVITY ANALYSIS",
        f"Matched seeds: {len(common_seeds)}",
        "",
    ]
    for _, row in summary_df.iterrows():
        scale = 1e3 if row.metric.endswith("_uS") else 1.0
        unit = " nS" if scale == 1e3 else ""
        lines.append(
            f"{row.condition:20s} | {row.label:25s}: median={row['median'] * scale:+.5f}{unit} "
            f"[IQR {row.q25 * scale:+.5f}, {row.q75 * scale:+.5f}]"
        )
    lines.extend(["", "PAIRED TESTS"])
    for _, row in tests_df.iterrows():
        lines.append(
            f"{row.comparison}: {row.test}, statistic={row.statistic:.4g}, "
            f"Holm p={fmt_p(row.p_holm)}, median paired difference={row.median_difference:.6g}, "
            f"95% bootstrap CI=[{row.ci_low:.6g}, {row.ci_high:.6g}], "
            f"rank-biserial={row.rank_biserial:.3f}, positive={row.n_positive}/{row.n}"
        )
    with open(output_dir / "structure_results.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines), flush=True)
    print(f"[DONE] Wrote {output_dir / 'structure_stats.csv'}", flush=True)
    print(f"[DONE] Wrote {output_dir / 'manuscript_values.tex'}", flush=True)


if __name__ == "__main__":
    main()
