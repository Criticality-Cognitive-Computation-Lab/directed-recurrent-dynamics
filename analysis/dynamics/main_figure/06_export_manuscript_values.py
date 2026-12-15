#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export every FV statistic needed for the manuscript.")
    p.add_argument("--analysis-dir", default=str(Path(__file__).resolve().parents[3] / "results/dynamics"))
    p.add_argument("--stem", default="export_manuscript_values")
    return p.parse_args()


def latex_name(text: str) -> str:
    parts = re.findall(r"[A-Za-z0-9]+", text)
    return "".join(part[:1].upper() + part[1:] for part in parts)


def fmt(value: float, digits: int = 4) -> str:
    if not np.isfinite(value):
        return "NA"
    return f"{value:.{digits}f}"


def fmt_p(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    if value < 1e-4:
        exponent = int(math.floor(math.log10(value)))
        mantissa = value / (10 ** exponent)
        return rf"{mantissa:.2f}\times10^{{{exponent}}}"
    return f"{value:.4f}"


def main() -> None:
    args = parse_args()
    root = Path(args.analysis_dir)
    group = pd.read_csv(root / "final_fv_group_summary.csv")
    omnibus = pd.read_csv(root / "final_fv_omnibus.csv")
    pairwise = pd.read_csv(root / "final_fv_pairwise.csv")
    final_metrics = pd.read_csv(root / "final_fv_metrics.csv")
    checkpoint = pd.read_csv(root / "checkpoint_fv_metrics.csv")
    checkpoint_summary = pd.read_csv(root / "checkpoint_fv_summary.csv")

    records: List[Dict[str, Any]] = []
    for _, row in group.iterrows():
        for key in ["n", "median", "q25", "q75", "median_ci_low", "median_ci_high", "mean", "std", "min", "max"]:
            records.append({"section": "final_group", "condition": row["condition"], "metric": key, "value": row[key]})
    for _, row in omnibus.iterrows():
        for key in ["statistic", "pvalue", "n_complete_seeds"]:
            records.append({"section": "omnibus", "test": row["test"], "metric": key, "value": row[key]})
    for _, row in pairwise.iterrows():
        comparison = f"{row['condition_a']}_vs_{row['condition_b']}"
        for key in [
            "n", "statistic", "pvalue", "p_holm", "median_difference", "median_diff_ci_low",
            "median_diff_ci_high", "mean_difference", "rank_biserial", "n_positive", "n_negative",
            "n_zero", "fraction_positive",
        ]:
            records.append({
                "section": "pairwise",
                "comparison": comparison,
                "family": row["family"],
                "alternative": row["alternative"],
                "metric": key,
                "value": row[key],
            })
    for _, row in checkpoint.iterrows():
        records.append({
            "section": "checkpoint_seed_curve",
            "seed": int(row["seed"]),
            "condition": row["condition"],
            "training_round": int(row["training_round"]),
            "metric": "fv",
            "value": float(row["fv"]),
        })
    for _, row in checkpoint_summary.iterrows():
        for key in ["n_seeds", "fv_mean", "fv_min", "fv_max", "fv_std"]:
            records.append({
                "section": "checkpoint_summary",
                "condition": row["condition"],
                "training_round": int(row["training_round"]),
                "metric": key,
                "value": row[key],
            })

    # Descriptive change from the first to final checkpoint, separately for each seed and condition.
    for (seed, condition), frame in checkpoint.groupby(["seed", "condition"]):
        frame = frame.sort_values("training_round")
        first = frame.iloc[0]
        last = frame.iloc[-1]
        records.extend([
            {"section": "checkpoint_change", "seed": int(seed), "condition": condition, "metric": "first_round", "value": int(first["training_round"])},
            {"section": "checkpoint_change", "seed": int(seed), "condition": condition, "metric": "first_fv", "value": float(first["fv"])},
            {"section": "checkpoint_change", "seed": int(seed), "condition": condition, "metric": "final_round", "value": int(last["training_round"])},
            {"section": "checkpoint_change", "seed": int(seed), "condition": condition, "metric": "final_fv", "value": float(last["fv"])},
            {"section": "checkpoint_change", "seed": int(seed), "condition": condition, "metric": "final_minus_first", "value": float(last["fv"] - first["fv"])},
        ])

    table = pd.DataFrame(records)
    table.to_csv(root / f"{args.stem}.csv", index=False)
    payload = {
        "analysis_dir": str(root),
        "final_metrics_rows": int(len(final_metrics)),
        "checkpoint_seeds": sorted(checkpoint["seed"].astype(int).unique().tolist()),
        "records": records,
    }
    (root / f"{args.stem}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    macros: List[str] = ["% Auto-generated manuscript values for the FV/dynamics figure."]
    for _, row in group.iterrows():
        stem = latex_name(row["condition"])
        macros.extend([
            rf"\newcommand{{\FV{stem}N}}{{{int(row['n'])}}}",
            rf"\newcommand{{\FV{stem}Median}}{{{fmt(row['median'], 3)}}}",
            rf"\newcommand{{\FV{stem}QTwentyFive}}{{{fmt(row['q25'], 3)}}}",
            rf"\newcommand{{\FV{stem}QSeventyFive}}{{{fmt(row['q75'], 3)}}}",
            rf"\newcommand{{\FV{stem}CILow}}{{{fmt(row['median_ci_low'], 3)}}}",
            rf"\newcommand{{\FV{stem}CIHigh}}{{{fmt(row['median_ci_high'], 3)}}}",
        ])
    omni = omnibus.iloc[0]
    macros.extend([
        rf"\newcommand{{\FVFriedmanStatistic}}{{{fmt(omni['statistic'], 2)}}}",
        rf"\newcommand{{\FVFriedmanP}}{{{fmt_p(omni['pvalue'])}}}",
        rf"\newcommand{{\FVFriedmanN}}{{{int(omni['n_complete_seeds'])}}}",
    ])
    for _, row in pairwise.iterrows():
        stem = latex_name(f"{row['condition_a']}Vs{row['condition_b']}")
        macros.extend([
            rf"\newcommand{{\FV{stem}Difference}}{{{fmt(row['median_difference'], 3)}}}",
            rf"\newcommand{{\FV{stem}CILow}}{{{fmt(row['median_diff_ci_low'], 3)}}}",
            rf"\newcommand{{\FV{stem}CIHigh}}{{{fmt(row['median_diff_ci_high'], 3)}}}",
            rf"\newcommand{{\FV{stem}P}}{{{fmt_p(row['p_holm'])}}}",
            rf"\newcommand{{\FV{stem}RBC}}{{{fmt(row['rank_biserial'], 3)}}}",
            rf"\newcommand{{\FV{stem}Positive}}{{{int(row['n_positive'])}}}",
            rf"\newcommand{{\FV{stem}N}}{{{int(row['n'])}}}",
        ])
    (root / f"{args.stem}.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    lines = ["FV / SPONTANEOUS--EVOKED ALIGNMENT: MANUSCRIPT VALUES", ""]
    lines.append("FINAL CONDITION SUMMARIES")
    for _, row in group.iterrows():
        lines.append(
            f"- {row['condition']}: n={int(row['n'])}; median={row['median']:.6f}; "
            f"IQR=[{row['q25']:.6f}, {row['q75']:.6f}]; "
            f"95% bootstrap CI=[{row['median_ci_low']:.6f}, {row['median_ci_high']:.6f}]; "
            f"mean={row['mean']:.6f}; SD={row['std']:.6f}."
        )
    lines.append("")
    lines.append(
        f"Friedman: chi-square={omni['statistic']:.6f}; p={omni['pvalue']:.8g}; "
        f"n={int(omni['n_complete_seeds'])}."
    )
    lines.append("")
    lines.append("PAIRED TESTS")
    for _, row in pairwise.iterrows():
        lines.append(
            f"- {row['condition_a']} vs {row['condition_b']} ({row['alternative']}, {row['family']}): "
            f"median paired difference={row['median_difference']:.6f}; "
            f"95% bootstrap CI=[{row['median_diff_ci_low']:.6f}, {row['median_diff_ci_high']:.6f}]; "
            f"raw p={row['pvalue']:.8g}; Holm p={row['p_holm']:.8g}; "
            f"rank-biserial={row['rank_biserial']:.6f}; "
            f"positive={int(row['n_positive'])}/{int(row['n'])}."
        )
    lines.append("")
    lines.append("CHECKPOINT CURVES (DESCRIPTIVE; seeds 999 and 1024 only)")
    for (seed, condition), frame in checkpoint.groupby(["seed", "condition"]):
        frame = frame.sort_values("training_round")
        lines.append(
            f"- Seed{seed} {condition}: r{int(frame.iloc[0]['training_round'])} FV={frame.iloc[0]['fv']:.6f}; "
            f"r{int(frame.iloc[-1]['training_round'])} FV={frame.iloc[-1]['fv']:.6f}; "
            f"change={frame.iloc[-1]['fv'] - frame.iloc[0]['fv']:.6f}."
        )
    (root / f"{args.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[DONE] {root / f'{args.stem}.csv'}")
    print(f"[DONE] {root / f'{args.stem}.json'}")
    print(f"[DONE] {root / f'{args.stem}.tex'}")
    print(f"[DONE] {root / f'{args.stem}.txt'}")


if __name__ == "__main__":
    main()
