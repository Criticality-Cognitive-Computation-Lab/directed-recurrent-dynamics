#!/usr/bin/env python3
"""
Export all manuscript-ready values for the post-offset E->E silencing control.

Inputs expected in --analysis-dir:
  rate_match_qc_by_seed.csv
  rate_match_qc_summary.csv
  silencing_completion_by_seed.csv
  silencing_completion_stats.csv
  analysis_included_seeds.csv          (preferred)
  analysis_excluded_seeds.csv          (optional)

Outputs:
  recurrent_silencing_manuscript_values.csv
  recurrent_silencing_manuscript_values.json
  recurrent_silencing_latex_macros.tex
  recurrent_silencing_results_snippet.txt

The statistical unit is the trained-network seed. Only seeds passing the
predefined formal E/I rate-matching QC are included.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_CONDITIONS = (
    "Trajectory_trained_postoffset_intact_v3",
    "Trajectory_trained_postoffset_silenced_v3",
)

METRIC_LABELS = {
    "cue_on_path_activity": "Cue-on path activity",
    "cue_on_trajectory_selectivity": "Cue-on trajectory selectivity",
    "cue_off_path_minus_offpath": "Cue-off path minus off-path activity",
    "cue_off_trajectory_selectivity": "Cue-off trajectory selectivity",
    "cue_off_late_trajectory_selectivity": "Late cue-off trajectory selectivity",
    "cue_off_positive_path_fraction": "Positive hidden-path fraction",
    "cue_off_position_tracking_tau": "Cue-off position-tracking Kendall tau",
    "cue_off_forward_minus_reverse": "Cue-off forward-minus-reverse evidence",
}


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float) != 0
    return series.astype(str).str.strip().str.lower().isin(
        {"true", "1", "yes", "y", "t"}
    )


def finite(values: pd.Series | np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    return x[np.isfinite(x)]


def fmt_num(value: float, digits: int = 3) -> str:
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


def macro_name(text: str) -> str:
    parts = re.findall(r"[A-Za-z0-9]+", text)
    return "".join(word[:1].upper() + word[1:] for word in parts)


def load_included_seeds(analysis_dir: Path, qc_seed: pd.DataFrame) -> list[int]:
    included_path = analysis_dir / "analysis_included_seeds.csv"
    if included_path.exists():
        d = pd.read_csv(included_path)
        seed_col = "training_seed" if "training_seed" in d.columns else d.columns[0]
        return sorted(d[seed_col].astype(int).unique().tolist())

    if "formal_rate_match_pass" not in qc_seed.columns:
        raise KeyError(
            "Neither analysis_included_seeds.csv nor formal_rate_match_pass "
            "in rate_match_qc_by_seed.csv was found."
        )
    keep = as_bool(qc_seed["formal_rate_match_pass"])
    return sorted(qc_seed.loc[keep, "training_seed"].astype(int).unique().tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis-dir",
        default=str(Path(__file__).resolve().parents[2] / "results/post_offset_silencing_v3"),
    )
    parser.add_argument(
        "--conditions",
        default=",".join(DEFAULT_CONDITIONS),
        help="Intact condition, then silenced condition.",
    )
    parser.add_argument(
        "--out-prefix",
        default="recurrent_silencing",
    )
    args = parser.parse_args()

    analysis_dir = Path(args.analysis_dir)
    condition_a, condition_b = [
        x.strip() for x in args.conditions.split(",") if x.strip()
    ]
    if not condition_a or not condition_b:
        raise ValueError("--conditions must contain exactly two condition names")

    qc_seed = pd.read_csv(analysis_dir / "rate_match_qc_by_seed.csv")
    qc_summary = pd.read_csv(analysis_dir / "rate_match_qc_summary.csv")
    completion_seed = pd.read_csv(analysis_dir / "silencing_completion_by_seed.csv")
    stats = pd.read_csv(analysis_dir / "silencing_completion_stats.csv")

    included = load_included_seeds(analysis_dir, qc_seed)
    included_set = set(included)
    qc = qc_seed[qc_seed["training_seed"].astype(int).isin(included_set)].copy()
    comp = completion_seed[
        completion_seed["training_seed"].astype(int).isin(included_set)
    ].copy()
    stat = stats[stats["n"].astype(int) == len(included)].copy()

    # If the stats file contains multiple analyses, restrict to the requested conditions.
    if {"condition_a", "condition_b"}.issubset(stat.columns):
        stat = stat[
            (stat["condition_a"] == condition_a)
            & (stat["condition_b"] == condition_b)
        ].copy()

    n_total = int(qc_seed["training_seed"].nunique())
    n_included = len(included)
    n_excluded = n_total - n_included

    records: list[dict[str, Any]] = []

    # Inclusion/QC overview.
    records.extend(
        [
            {
                "section": "sample",
                "metric": "requested_network_seeds",
                "value": n_total,
            },
            {
                "section": "sample",
                "metric": "included_network_seeds",
                "value": n_included,
            },
            {
                "section": "sample",
                "metric": "excluded_network_seeds",
                "value": n_excluded,
            },
            {
                "section": "sample",
                "metric": "formal_qc_pass_fraction",
                "value": n_included / n_total if n_total else np.nan,
            },
        ]
    )

    # Recompute QC summaries on exactly the included seeds.
    for epoch in ("cue_on", "cue_off"):
        for cell in ("e", "i"):
            intact_col = f"intact_{epoch}_{cell}_rate"
            silenced_col = f"silenced_{epoch}_{cell}_rate"
            if intact_col not in qc or silenced_col not in qc:
                continue
            intact = qc[intact_col].to_numpy(float)
            silenced = qc[silenced_col].to_numpy(float)
            ratio = silenced / np.maximum(intact, 1e-12)
            rel = ratio - 1.0
            prefix = f"{epoch}_{cell}_rate"
            values = {
                "intact_median_hz": np.nanmedian(intact),
                "silenced_median_hz": np.nanmedian(silenced),
                "median_silenced_over_intact": np.nanmedian(ratio),
                "median_absolute_relative_error": np.nanmedian(np.abs(rel)),
                "p05_ratio": np.nanpercentile(ratio, 5),
                "p95_ratio": np.nanpercentile(ratio, 95),
                "fraction_within_10pct": np.nanmean(np.abs(rel) <= 0.10),
                "fraction_within_15pct": np.nanmean(np.abs(rel) <= 0.15),
            }
            for suffix, value in values.items():
                records.append(
                    {
                        "section": "rate_qc",
                        "metric": f"{prefix}_{suffix}",
                        "value": float(value),
                    }
                )

    # Cue-on spike identity diagnostics when available.
    for col in (
        "cue_on_spike_jaccard",
        "cue_on_spikes_identical",
    ):
        if col in qc.columns:
            vals = qc[col]
            if col.endswith("identical"):
                value = float(as_bool(vals).mean())
                metric = "cue_on_exact_identity_fraction"
            else:
                value = float(np.nanmedian(vals.astype(float)))
                metric = "cue_on_jaccard_median"
            records.append({"section": "rate_qc", "metric": metric, "value": value})

    # Condition medians and paired statistics for every reported metric.
    for _, row in stat.iterrows():
        metric = str(row["metric"])
        subset = comp[comp["condition"].isin([condition_a, condition_b])]
        pivot = subset.pivot(
            index="training_seed", columns="condition", values=metric
        )[[condition_a, condition_b]].dropna()

        a = finite(pivot[condition_a])
        b = finite(pivot[condition_b])
        if len(a) != len(b):
            raise RuntimeError(f"Pairing failure for {metric}")

        base = {
            "section": "effect",
            "metric": metric,
            "label": METRIC_LABELS.get(metric, metric),
            "n": int(row["n"]),
            "intact_median": float(np.median(a)),
            "silenced_median": float(np.median(b)),
            "median_a_minus_b": float(row["median_a_minus_b"]),
            "ci_low": float(row["ci_low"]),
            "ci_high": float(row["ci_high"]),
            "p_signflip_greater": float(row["p_signflip_greater"]),
            "fraction_a_greater_b": float(row["fraction_a_greater_b"]),
        }
        records.append(base)

    out_table = pd.DataFrame(records)
    csv_path = analysis_dir / f"{args.out_prefix}_manuscript_values.csv"
    out_table.to_csv(csv_path, index=False)

    json_obj = {
        "analysis_dir": str(analysis_dir),
        "condition_a": condition_a,
        "condition_b": condition_b,
        "included_seeds": included,
        "n_total": n_total,
        "n_included": n_included,
        "n_excluded": n_excluded,
        "values": records,
    }
    json_path = analysis_dir / f"{args.out_prefix}_manuscript_values.json"
    json_path.write_text(json.dumps(json_obj, indent=2), encoding="utf-8")

    # LaTeX macros.
    macros: list[str] = [
        "% Auto-generated by 07_export_manuscript_values.py",
        rf"\newcommand{{\RecSilNRequested}}{{{n_total}}}",
        rf"\newcommand{{\RecSilNIncluded}}{{{n_included}}}",
        rf"\newcommand{{\RecSilNExcluded}}{{{n_excluded}}}",
    ]
    for record in records:
        section = record.get("section")
        metric = str(record.get("metric"))
        if section == "effect":
            stem = macro_name(metric)
            macros.extend(
                [
                    rf"\newcommand{{\RecSil{stem}IntactMedian}}{{{fmt_num(record['intact_median'])}}}",
                    rf"\newcommand{{\RecSil{stem}SilencedMedian}}{{{fmt_num(record['silenced_median'])}}}",
                    rf"\newcommand{{\RecSil{stem}Difference}}{{{fmt_num(record['median_a_minus_b'])}}}",
                    rf"\newcommand{{\RecSil{stem}CILow}}{{{fmt_num(record['ci_low'])}}}",
                    rf"\newcommand{{\RecSil{stem}CIHigh}}{{{fmt_num(record['ci_high'])}}}",
                    rf"\newcommand{{\RecSil{stem}P}}{{{fmt_p(record['p_signflip_greater'])}}}",
                    rf"\newcommand{{\RecSil{stem}Fraction}}{{{fmt_num(record['fraction_a_greater_b'])}}}",
                ]
            )
        elif section == "rate_qc" and "value" in record:
            stem = macro_name(metric)
            macros.append(
                rf"\newcommand{{\RecSilQC{stem}}}{{{fmt_num(float(record['value']))}}}"
            )

    tex_path = analysis_dir / f"{args.out_prefix}_latex_macros.tex"
    tex_path.write_text("\n".join(macros) + "\n", encoding="utf-8")

    # Human-readable report.
    effects = [r for r in records if r.get("section") == "effect"]
    lines = [
        "POST-OFFSET E->E SILENCING: MANUSCRIPT VALUES",
        f"Included trained-network realizations: {n_included}/{n_total}",
        f"Excluded by prespecified formal E/I rate QC: {n_excluded}",
        "",
        "PAIRED EFFECTS (intact minus silenced):",
    ]
    for r in effects:
        lines.append(
            f"- {r['label']}: intact median={r['intact_median']:.6f}; "
            f"silenced median={r['silenced_median']:.6f}; "
            f"median paired difference={r['median_a_minus_b']:.6f}; "
            f"95% bootstrap CI=[{r['ci_low']:.6f}, {r['ci_high']:.6f}]; "
            f"one-sided paired sign-flip p={r['p_signflip_greater']:.8g}; "
            f"fraction intact>silenced={r['fraction_a_greater_b']:.3f}; "
            f"n={r['n']}."
        )

    txt_path = analysis_dir / f"{args.out_prefix}_results_snippet.txt"
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[DONE] {csv_path}")
    print(f"[DONE] {json_path}")
    print(f"[DONE] {tex_path}")
    print(f"[DONE] {txt_path}")
    print(f"[INFO] included={n_included}/{n_total}")


if __name__ == "__main__":
    main()
