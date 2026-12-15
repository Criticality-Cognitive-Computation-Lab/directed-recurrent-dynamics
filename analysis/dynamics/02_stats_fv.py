"""Paired nonparametric statistics for Raw, Plasticity-only, and Trajectory-trained FV."""
from __future__ import annotations

from pathlib import Path
import argparse
import itertools
import os
from typing import Dict, List

import numpy as np
import pandas as pd
import scipy.stats as stats

DEFAULT_EXPERIMENTS = "Raw,Plasticity_only,Trajectory_trained"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=str, default=str(Path(__file__).resolve().parents[2] / "results"))
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--metrics", type=str, default=None)
    parser.add_argument("--exp-names", type=str, default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260715)
    return parser.parse_args()


def holm_adjust(pvalues: List[float]) -> List[float]:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        value = (m - rank) * p[idx]
        running = max(running, value)
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def rank_biserial_paired(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a - b, dtype=float)
    diff = diff[diff != 0]
    if diff.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(diff))
    w_pos = float(np.sum(ranks[diff > 0]))
    w_neg = float(np.sum(ranks[diff < 0]))
    return (w_pos - w_neg) / (w_pos + w_neg)


def bootstrap_ci(diff: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    diff = np.asarray(diff, dtype=float)
    if diff.size == 0:
        return np.nan, np.nan
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    boot = np.median(diff[idx], axis=1)
    return tuple(np.quantile(boot, [0.025, 0.975]).tolist())


def paired_test(a: np.ndarray, b: np.ndarray, alternative: str) -> Dict:
    diff = a - b
    try:
        test = stats.wilcoxon(a, b, alternative=alternative, zero_method="wilcox", method="auto")
        statistic, pvalue = float(test.statistic), float(test.pvalue)
    except ValueError:
        statistic, pvalue = 0.0, 1.0
    return {
        "statistic": statistic,
        "pvalue": pvalue,
        "median_difference": float(np.median(diff)),
        "mean_difference": float(np.mean(diff)),
        "rank_biserial": float(rank_biserial_paired(a, b)),
        "n_positive": int(np.sum(diff > 0)),
        "n_negative": int(np.sum(diff < 0)),
        "n_zero": int(np.sum(diff == 0)),
        "n": int(diff.size),
    }


def main() -> None:
    args = parse_args()
    if args.output_dir is None:
        args.output_dir = os.path.join(args.results_root, "dynamics")
    if args.metrics is None:
        args.metrics = os.path.join(args.output_dir, "pca_metrics.csv")
    os.makedirs(args.output_dir, exist_ok=True)

    exp_names = [x.strip() for x in args.exp_names.split(",") if x.strip()]
    if len(exp_names) != 3:
        raise ValueError("This script expects exactly three matched conditions.")

    df = pd.read_csv(args.metrics)
    value_col = "fv" if "fv" in df.columns else "fv_mean"
    pivot = df.pivot_table(index="seed", columns="exp_name", values=value_col, aggfunc="first")
    missing_cols = [name for name in exp_names if name not in pivot.columns]
    if missing_cols:
        raise RuntimeError(f"Missing conditions: {missing_cols}")
    paired = pivot[exp_names].dropna().sort_index()
    if len(paired) < 3:
        raise RuntimeError("Fewer than three complete paired seeds.")

    arrays = [paired[name].to_numpy() for name in exp_names]
    friedman = stats.friedmanchisquare(*arrays)

    summary_rows = []
    rng = np.random.default_rng(args.bootstrap_seed)
    for name in exp_names:
        vals = paired[name].to_numpy()
        boot_idx = rng.integers(0, len(vals), size=(args.bootstrap, len(vals)))
        med_boot = np.median(vals[boot_idx], axis=1)
        lo, hi = np.quantile(med_boot, [0.025, 0.975])
        summary_rows.append(
            {
                "exp_name": name,
                "n": len(vals),
                "median": float(np.median(vals)),
                "q25": float(np.quantile(vals, 0.25)),
                "q75": float(np.quantile(vals, 0.75)),
                "median_ci_low": float(lo),
                "median_ci_high": float(hi),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)),
            }
        )

    # Two pre-specified directional tests and one exploratory control comparison.
    comparisons = [
        ("Trajectory_trained", "Plasticity_only", "greater", "primary"),
        ("Trajectory_trained", "Raw", "greater", "primary"),
        ("Plasticity_only", "Raw", "two-sided", "exploratory"),
    ]
    test_rows = []
    raw_p = []
    for a_name, b_name, alternative, family in comparisons:
        result = paired_test(paired[a_name].to_numpy(), paired[b_name].to_numpy(), alternative)
        lo, hi = bootstrap_ci(
            paired[a_name].to_numpy() - paired[b_name].to_numpy(), args.bootstrap, rng
        )
        row = {
            "condition_a": a_name,
            "condition_b": b_name,
            "alternative": alternative,
            "family": family,
            **result,
            "median_diff_ci_low": float(lo),
            "median_diff_ci_high": float(hi),
        }
        test_rows.append(row)
        raw_p.append(result["pvalue"])

    adjusted = holm_adjust(raw_p)
    for row, p_adj in zip(test_rows, adjusted):
        row["p_holm"] = p_adj

    omnibus = pd.DataFrame(
        [
            {
                "test": "friedman",
                "statistic": float(friedman.statistic),
                "pvalue": float(friedman.pvalue),
                "n_complete_seeds": len(paired),
            }
        ]
    )
    summary = pd.DataFrame(summary_rows)
    tests = pd.DataFrame(test_rows)

    paired.to_csv(os.path.join(args.output_dir, "pca_complete_pairs.csv"))
    summary.to_csv(os.path.join(args.output_dir, "pca_group_summary.csv"), index=False)
    omnibus.to_csv(os.path.join(args.output_dir, "pca_omnibus.csv"), index=False)
    tests.to_csv(os.path.join(args.output_dir, "pca_pairwise.csv"), index=False)

    print(omnibus.to_string(index=False))
    print(summary.to_string(index=False))
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
