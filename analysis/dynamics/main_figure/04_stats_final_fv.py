#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from common import CONDITION_ORDER, bootstrap_median_ci, holm_adjust, parse_str_spec, rank_biserial_paired


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Paired nonparametric statistics for final FV.")
    p.add_argument("--metrics", default=str(Path(__file__).resolve().parents[3] / "results/dynamics/final_fv_metrics.csv"))
    p.add_argument("--output-dir", default=str(Path(__file__).resolve().parents[3] / "results/dynamics"))
    p.add_argument("--conditions", default=",".join(CONDITION_ORDER))
    p.add_argument("--bootstrap", type=int, default=20000)
    p.add_argument("--bootstrap-seed", type=int, default=20260715)
    return p.parse_args()


def paired_test(a: np.ndarray, b: np.ndarray, alternative: str) -> Dict:
    diff = np.asarray(a, float) - np.asarray(b, float)
    try:
        result = stats.wilcoxon(a, b, alternative=alternative, zero_method="wilcox", method="auto")
        statistic, pvalue = float(result.statistic), float(result.pvalue)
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
        "fraction_positive": float(np.mean(diff > 0)),
        "n": int(len(diff)),
    }


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    conditions = parse_str_spec(args.conditions)
    if len(conditions) != 3:
        raise ValueError("Exactly three conditions are required")
    df = pd.read_csv(args.metrics)
    value_col = "fv" if "fv" in df.columns else "fv_mean"
    condition_col = "exp_name" if "exp_name" in df.columns else "condition"
    pivot = df.pivot_table(index="seed", columns=condition_col, values=value_col, aggfunc="first")
    missing = [c for c in conditions if c not in pivot.columns]
    if missing:
        raise RuntimeError(f"Missing conditions: {missing}")
    paired = pivot[conditions].dropna().sort_index()
    if len(paired) < 3:
        raise RuntimeError("Fewer than three complete paired seeds")
    paired.to_csv(output / "final_fv_complete_pairs.csv")

    arrays = [paired[c].to_numpy(float) for c in conditions]
    friedman = stats.friedmanchisquare(*arrays)
    omnibus = pd.DataFrame([{
        "test": "friedman",
        "statistic": float(friedman.statistic),
        "pvalue": float(friedman.pvalue),
        "n_complete_seeds": int(len(paired)),
    }])
    omnibus.to_csv(output / "final_fv_omnibus.csv", index=False)

    summary_rows = []
    for idx, condition in enumerate(conditions):
        values = paired[condition].to_numpy(float)
        median, low, high = bootstrap_median_ci(values, args.bootstrap, args.bootstrap_seed + idx)
        summary_rows.append({
            "condition": condition,
            "n": int(len(values)),
            "median": median,
            "q25": float(np.quantile(values, 0.25)),
            "q75": float(np.quantile(values, 0.75)),
            "median_ci_low": low,
            "median_ci_high": high,
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        })
    pd.DataFrame(summary_rows).to_csv(output / "final_fv_group_summary.csv", index=False)

    comparisons = [
        ("Trajectory_trained", "Plasticity_only", "greater", "primary"),
        ("Trajectory_trained", "Raw", "greater", "primary"),
        ("Plasticity_only", "Raw", "two-sided", "exploratory"),
    ]
    rows: List[Dict] = []
    raw_p: List[float] = []
    for idx, (a_name, b_name, alternative, family) in enumerate(comparisons):
        a = paired[a_name].to_numpy(float)
        b = paired[b_name].to_numpy(float)
        result = paired_test(a, b, alternative)
        med, low, high = bootstrap_median_ci(a - b, args.bootstrap, args.bootstrap_seed + 100 + idx)
        row = {
            "condition_a": a_name,
            "condition_b": b_name,
            "alternative": alternative,
            "family": family,
            **result,
            "median_difference": med,
            "median_diff_ci_low": low,
            "median_diff_ci_high": high,
        }
        rows.append(row)
        raw_p.append(result["pvalue"])
    adjusted = holm_adjust(raw_p)
    for row, p_holm in zip(rows, adjusted):
        row["p_holm"] = float(p_holm)
    pairwise = pd.DataFrame(rows)
    pairwise.to_csv(output / "final_fv_pairwise.csv", index=False)

    print(omnibus.to_string(index=False))
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(pairwise.to_string(index=False))


if __name__ == "__main__":
    main()
