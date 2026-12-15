#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from completion_utils import CONDITION_ORDER, bootstrap_ci

METRICS = [
    "early_late_alignment",
    "local_displacement_alignment",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Paired nonparametric statistics for cue-off directional alignment."
    )
    p.add_argument("--metrics", required=True, help="peak_order_metrics.csv")
    p.add_argument("--output-dir", default=None)
    return p.parse_args()


def holm(pvals: List[float]) -> List[float]:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    out = np.full_like(p, np.nan)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p[idx])
        running = max(running, value)
        out[idx] = running
    return out.tolist()


def paired_test(wide: pd.DataFrame, a: str, b: str) -> Dict:
    empty = {
        "n": 0,
        "statistic": np.nan,
        "p": np.nan,
        "median_diff": np.nan,
        "ci_low": np.nan,
        "ci_high": np.nan,
        "n_positive": 0,
    }
    if a not in wide.columns or b not in wide.columns:
        return empty
    pair = wide[[a, b]].dropna()
    if len(pair) < 2:
        return {**empty, "n": len(pair)}
    try:
        res = wilcoxon(pair[a], pair[b], alternative="greater")
        stat, p = float(res.statistic), float(res.pvalue)
    except ValueError:
        stat, p = 0.0, 1.0
    diff = pair[a].to_numpy() - pair[b].to_numpy()
    med, lo, hi = bootstrap_ci(diff, seed=0)
    return {
        "n": len(pair),
        "statistic": stat,
        "p": p,
        "median_diff": med,
        "ci_low": lo,
        "ci_high": hi,
        "n_positive": int(np.sum(diff > 0)),
    }


def main() -> None:
    args = parse_args()
    metrics_path = Path(args.metrics)
    out = Path(args.output_dir) if args.output_dir else metrics_path.parent
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(metrics_path)

    missing = [m for m in METRICS if m not in df.columns]
    if missing:
        raise KeyError(f"Missing metrics in {metrics_path}: {missing}")

    summary_rows = []
    test_rows = []
    comparisons = [
        ("Trajectory_trained", "Plasticity_only"),
        ("Trajectory_trained", "Raw"),
    ]

    for metric in METRICS:
        for prefix in sorted(df["prefix"].unique()):
            sub = df[df["prefix"] == prefix]
            for condition in CONDITION_ORDER:
                vals = sub.loc[sub["condition"] == condition, metric].dropna().to_numpy()
                med, lo, hi = bootstrap_ci(vals, seed=int(prefix))
                summary_rows.append(
                    {
                        "scope": "prefix",
                        "prefix": int(prefix),
                        "metric": metric,
                        "condition": condition,
                        "n": len(vals),
                        "median": med,
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )

            wide = sub.pivot(index="training_seed", columns="condition", values=metric)
            complete = wide.reindex(columns=CONDITION_ORDER).dropna()
            if len(complete) >= 2:
                fr = friedmanchisquare(
                    *(complete[c].to_numpy() for c in CONDITION_ORDER)
                )
                test_rows.append(
                    {
                        "scope": "prefix",
                        "prefix": int(prefix),
                        "metric": metric,
                        "test": "friedman",
                        "condition_a": "all",
                        "condition_b": "all",
                        "n": len(complete),
                        "statistic": float(fr.statistic),
                        "p_raw": float(fr.pvalue),
                        "p_holm": float(fr.pvalue),
                        "median_paired_difference": np.nan,
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "n_positive": np.nan,
                    }
                )

            temp = []
            raw_p = []
            for a, b in comparisons:
                result = paired_test(wide, a, b)
                temp.append((a, b, result))
                raw_p.append(result["p"])
            corrected = holm(raw_p) if all(np.isfinite(raw_p)) else raw_p
            for (a, b, result), p_holm in zip(temp, corrected):
                test_rows.append(
                    {
                        "scope": "prefix",
                        "prefix": int(prefix),
                        "metric": metric,
                        "test": "paired_wilcoxon_greater",
                        "condition_a": a,
                        "condition_b": b,
                        "n": result["n"],
                        "statistic": result["statistic"],
                        "p_raw": result["p"],
                        "p_holm": p_holm,
                        "median_paired_difference": result["median_diff"],
                        "ci_low": result["ci_low"],
                        "ci_high": result["ci_high"],
                        "n_positive": result["n_positive"],
                    }
                )

        agg = df.groupby(["training_seed", "condition"], as_index=False)[metric].mean()
        for condition in CONDITION_ORDER:
            vals = agg.loc[agg["condition"] == condition, metric].dropna().to_numpy()
            med, lo, hi = bootstrap_ci(vals, seed=11)
            summary_rows.append(
                {
                    "scope": "across_prefixes",
                    "prefix": 0,
                    "metric": metric,
                    "condition": condition,
                    "n": len(vals),
                    "median": med,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )

        wide = agg.pivot(index="training_seed", columns="condition", values=metric)
        complete = wide.reindex(columns=CONDITION_ORDER).dropna()
        if len(complete) >= 2:
            fr = friedmanchisquare(*(complete[c].to_numpy() for c in CONDITION_ORDER))
            test_rows.append(
                {
                    "scope": "across_prefixes",
                    "prefix": 0,
                    "metric": metric,
                    "test": "friedman",
                    "condition_a": "all",
                    "condition_b": "all",
                    "n": len(complete),
                    "statistic": float(fr.statistic),
                    "p_raw": float(fr.pvalue),
                    "p_holm": float(fr.pvalue),
                    "median_paired_difference": np.nan,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "n_positive": np.nan,
                }
            )

        temp = []
        raw_p = []
        for a, b in comparisons:
            result = paired_test(wide, a, b)
            temp.append((a, b, result))
            raw_p.append(result["p"])
        corrected = holm(raw_p) if all(np.isfinite(raw_p)) else raw_p
        for (a, b, result), p_holm in zip(temp, corrected):
            test_rows.append(
                {
                    "scope": "across_prefixes",
                    "prefix": 0,
                    "metric": metric,
                    "test": "paired_wilcoxon_greater",
                    "condition_a": a,
                    "condition_b": b,
                    "n": result["n"],
                    "statistic": result["statistic"],
                    "p_raw": result["p"],
                    "p_holm": p_holm,
                    "median_paired_difference": result["median_diff"],
                    "ci_low": result["ci_low"],
                    "ci_high": result["ci_high"],
                    "n_positive": result["n_positive"],
                }
            )

    summary = pd.DataFrame(summary_rows)
    tests = pd.DataFrame(test_rows)
    summary.to_csv(out / "completion_metric_summary.csv", index=False)
    tests.to_csv(out / "completion_metric_stats.csv", index=False)

    def summary_row(metric: str, condition: str) -> pd.Series:
        return summary[
            (summary.scope == "across_prefixes")
            & (summary.metric == metric)
            & (summary.condition == condition)
        ].iloc[0]

    def test_row(metric: str, control: str) -> pd.Series:
        return tests[
            (tests.scope == "across_prefixes")
            & (tests.metric == metric)
            & (tests.condition_a == "Trajectory_trained")
            & (tests.condition_b == control)
        ].iloc[0]

    el_tr = summary_row("early_late_alignment", "Trajectory_trained")
    el_po = summary_row("early_late_alignment", "Plasticity_only")
    el_raw = summary_row("early_late_alignment", "Raw")
    el_tp = test_row("early_late_alignment", "Plasticity_only")
    el_rr = test_row("early_late_alignment", "Raw")

    loc_tr = summary_row("local_displacement_alignment", "Trajectory_trained")
    loc_po = summary_row("local_displacement_alignment", "Plasticity_only")
    loc_raw = summary_row("local_displacement_alignment", "Raw")
    loc_tp = test_row("local_displacement_alignment", "Plasticity_only")
    loc_rr = test_row("local_displacement_alignment", "Raw")

    tex = f"""% Auto-generated by 03_stats_completion.py
\\newcommand{{\\CompletionTrainedMedian}}{{{el_tr['median']:.3f}}}
\\newcommand{{\\CompletionTrainedCI}}{{[{el_tr['ci_low']:.3f}, {el_tr['ci_high']:.3f}]}}
\\newcommand{{\\CompletionPlasticityMedian}}{{{el_po['median']:.3f}}}
\\newcommand{{\\CompletionRawMedian}}{{{el_raw['median']:.3f}}}
\\newcommand{{\\CompletionVsPlasticityEffect}}{{{el_tp['median_paired_difference']:.3f}}}
\\newcommand{{\\CompletionVsPlasticityCI}}{{[{el_tp['ci_low']:.3f}, {el_tp['ci_high']:.3f}]}}
\\newcommand{{\\CompletionVsPlasticityP}}{{{el_tp['p_holm']:.3g}}}
\\newcommand{{\\CompletionVsRawEffect}}{{{el_rr['median_paired_difference']:.3f}}}
\\newcommand{{\\CompletionVsRawP}}{{{el_rr['p_holm']:.3g}}}
\\newcommand{{\\LocalAlignmentTrainedMedian}}{{{loc_tr['median']:.3f}}}
\\newcommand{{\\LocalAlignmentTrainedCI}}{{[{loc_tr['ci_low']:.3f}, {loc_tr['ci_high']:.3f}]}}
\\newcommand{{\\LocalAlignmentPlasticityMedian}}{{{loc_po['median']:.3f}}}
\\newcommand{{\\LocalAlignmentRawMedian}}{{{loc_raw['median']:.3f}}}
\\newcommand{{\\LocalAlignmentVsPlasticityEffect}}{{{loc_tp['median_paired_difference']:.3f}}}
\\newcommand{{\\LocalAlignmentVsPlasticityCI}}{{[{loc_tp['ci_low']:.3f}, {loc_tp['ci_high']:.3f}]}}
\\newcommand{{\\LocalAlignmentVsPlasticityP}}{{{loc_tp['p_holm']:.3g}}}
\\newcommand{{\\LocalAlignmentVsRawEffect}}{{{loc_rr['median_paired_difference']:.3f}}}
\\newcommand{{\\LocalAlignmentVsRawP}}{{{loc_rr['p_holm']:.3g}}}
"""
    (out / "completion_manuscript_values.tex").write_text(tex)
    print(f"[SAVED] completion statistics in {out}")


if __name__ == "__main__":
    main()
