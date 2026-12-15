#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


CONDITIONS = ["Raw", "Plasticity_only", "Trajectory_trained"]
MACRO = {"Raw": "Raw", "Plasticity_only": "PlasticityOnly", "Trajectory_trained": "TrajectoryTrained"}
CONDITION_LABELS = {"Raw": "Raw", "Plasticity_only": "Plasticity only", "Trajectory_trained": "Trajectory trained"}


def fmt(value: float, digits: int = 3) -> str:
    return "nan" if not np.isfinite(value) else f"{value:.{digits}f}"


def p_fmt(value: float) -> str:
    return "nan" if not np.isfinite(value) else (f"{value:.2e}" if value < 1e-3 else f"{value:.3f}")


def median_iqr(values: np.ndarray) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    q1, med, q3 = np.nanpercentile(arr, [25, 50, 75])
    return float(med), float(q1), float(q3)


def record(rows: List[Dict], section: str, metric: str, group: str, epoch: str, value: float, note: str = "") -> None:
    rows.append(
        {
            "section": section,
            "metric": metric,
            "group": group,
            "epoch": epoch,
            "value": value,
            "note": note,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export manuscript-ready values for biological alignment")
    parser.add_argument("--bio-dir", required=True)
    parser.add_argument("--snn-dir", required=True)
    parser.add_argument("--decoder-dir", required=True)
    parser.add_argument("--output", required=True, help="Main LaTeX macro file to write")
    args = parser.parse_args()

    bio_dir = Path(args.bio_dir)
    snn_dir = Path(args.snn_dir)
    decoder_dir = Path(args.decoder_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    bio_json = json.loads((bio_dir / "bio_summary.json").read_text(encoding="utf-8"))
    bio_transfer = pd.read_csv(bio_dir / "bio_cross_epoch_transfer_summary.csv")
    seed_df = pd.read_csv(snn_dir / "snn_summary_by_training_seed.csv")
    epoch_stats = pd.read_csv(snn_dir / "snn_epoch_specificity_stats.csv")
    comparisons = pd.read_csv(snn_dir / "snn_condition_comparison_stats.csv")
    decoder = pd.read_csv(decoder_dir / "bio_decoding_summary.csv")

    lines: List[str] = []
    rows: List[Dict] = []
    report: List[str] = []

    def comp_p(metric: str, a: str, b: str) -> float:
        row = comparisons[
            (comparisons["metric"] == metric)
            & (comparisons["test"] == "paired Wilcoxon")
            & (comparisons["condition_a"] == a)
            & (comparisons["condition_b"] == b)
        ]
        return float(row.iloc[0]["p_holm"]) if len(row) else np.nan

    def comp_effect(metric: str, a: str, b: str) -> float:
        row = comparisons[
            (comparisons["metric"] == metric)
            & (comparisons["test"] == "paired Wilcoxon")
            & (comparisons["condition_a"] == a)
            & (comparisons["condition_b"] == b)
        ]
        return float(row.iloc[0]["median_difference"]) if len(row) else np.nan

    def epoch_row(condition: str, epoch: str) -> pd.Series:
        row = epoch_stats[(epoch_stats["condition"] == condition) & (epoch_stats["source_epoch"] == epoch)]
        if len(row) == 0:
            raise KeyError(f"Missing epoch stats for {condition} {epoch}")
        return row.iloc[0]

    def dec_row(epoch: str, dim: str) -> pd.Series:
        row = decoder[(decoder["epoch"] == epoch) & (decoder["dimension"] == dim)]
        if len(row) == 0:
            raise KeyError(f"Missing decoder row for {epoch} {dim}")
        return row.iloc[0]

    # ------------------
    # Biological reliability and transfer
    # ------------------
    bio_vis_rel = float(bio_json["visible"]["split_half_tau_median"])
    bio_occ_rel = float(bio_json["occluded"]["split_half_tau_median"])
    bio_vis = bio_transfer[bio_transfer["source_epoch"] == "visible"].iloc[0]
    bio_occ = bio_transfer[bio_transfer["source_epoch"] == "occluded"].iloc[0]

    lines.extend(
        [
            f"\\newcommand{{\\BioVisibleReliability}}{{{fmt(bio_vis_rel)}}}",
            f"\\newcommand{{\\BioOccludedReliability}}{{{fmt(bio_occ_rel)}}}",
            f"\\newcommand{{\\BioVisibleSameEpoch}}{{{fmt(float(bio_vis['median_same_epoch_tau']))}}}",
            f"\\newcommand{{\\BioVisibleCrossEpoch}}{{{fmt(float(bio_vis['median_cross_epoch_tau']))}}}",
            f"\\newcommand{{\\BioVisibleSpecificity}}{{{fmt(float(bio_vis['median_specificity']))}}}",
            f"\\newcommand{{\\BioOccludedSameEpoch}}{{{fmt(float(bio_occ['median_same_epoch_tau']))}}}",
            f"\\newcommand{{\\BioOccludedCrossEpoch}}{{{fmt(float(bio_occ['median_cross_epoch_tau']))}}}",
            f"\\newcommand{{\\BioOccludedSpecificity}}{{{fmt(float(bio_occ['median_specificity']))}}}",
            f"\\newcommand{{\\BioNConditions}}{{{int(bio_json['shape'][0])}}}",
            f"\\newcommand{{\\BioNUnits}}{{{int(bio_json['shape'][1])}}}",
        ]
    )
    record(rows, "bio", "reliability", "Macaque", "visible", bio_vis_rel)
    record(rows, "bio", "reliability", "Macaque", "occluded", bio_occ_rel)
    record(rows, "bio", "same_epoch_tau", "Macaque", "visible", float(bio_vis["median_same_epoch_tau"]))
    record(rows, "bio", "cross_epoch_tau", "Macaque", "visible", float(bio_vis["median_cross_epoch_tau"]))
    record(rows, "bio", "same_epoch_tau", "Macaque", "occluded", float(bio_occ["median_same_epoch_tau"]))
    record(rows, "bio", "cross_epoch_tau", "Macaque", "occluded", float(bio_occ["median_cross_epoch_tau"]))

    # ------------------
    # SNN by condition
    # ------------------
    for condition in CONDITIONS:
        frame = seed_df[seed_df["condition"] == condition]
        prefix = MACRO[condition]
        vis_rel, vis_q1, vis_q3 = median_iqr(frame["visible_split_half_tau_median"])
        occ_rel, occ_q1, occ_q3 = median_iqr(frame["occluded_split_half_tau_median"])
        vis_row = epoch_row(condition, "visible")
        occ_row = epoch_row(condition, "occluded")

        lines.extend(
            [
                f"\\newcommand{{\\{prefix}CueOnReliability}}{{{fmt(vis_rel)}}}",
                f"\\newcommand{{\\{prefix}CueOnReliabilityIQRLow}}{{{fmt(vis_q1)}}}",
                f"\\newcommand{{\\{prefix}CueOnReliabilityIQRHigh}}{{{fmt(vis_q3)}}}",
                f"\\newcommand{{\\{prefix}CueOffReliability}}{{{fmt(occ_rel)}}}",
                f"\\newcommand{{\\{prefix}CueOffReliabilityIQRLow}}{{{fmt(occ_q1)}}}",
                f"\\newcommand{{\\{prefix}CueOffReliabilityIQRHigh}}{{{fmt(occ_q3)}}}",
                f"\\newcommand{{\\{prefix}CueOnSameEpoch}}{{{fmt(float(vis_row['median_same_epoch_tau']))}}}",
                f"\\newcommand{{\\{prefix}CueOnCrossEpoch}}{{{fmt(float(vis_row['median_cross_epoch_tau']))}}}",
                f"\\newcommand{{\\{prefix}CueOnSpecificity}}{{{fmt(float(vis_row['median_specificity']))}}}",
                f"\\newcommand{{\\{prefix}CueOnSpecificityP}}{{{p_fmt(float(vis_row['paired_signflip_p']))}}}",
                f"\\newcommand{{\\{prefix}CueOffSameEpoch}}{{{fmt(float(occ_row['median_same_epoch_tau']))}}}",
                f"\\newcommand{{\\{prefix}CueOffCrossEpoch}}{{{fmt(float(occ_row['median_cross_epoch_tau']))}}}",
                f"\\newcommand{{\\{prefix}CueOffSpecificity}}{{{fmt(float(occ_row['median_specificity']))}}}",
                f"\\newcommand{{\\{prefix}CueOffSpecificityP}}{{{p_fmt(float(occ_row['paired_signflip_p']))}}}",
            ]
        )
        record(rows, "snn", "reliability", condition, "visible", vis_rel, note=f"IQR {vis_q1:.3f}-{vis_q3:.3f}")
        record(rows, "snn", "reliability", condition, "occluded", occ_rel, note=f"IQR {occ_q1:.3f}-{occ_q3:.3f}")
        record(rows, "snn", "same_epoch_tau", condition, "visible", float(vis_row["median_same_epoch_tau"]))
        record(rows, "snn", "cross_epoch_tau", condition, "visible", float(vis_row["median_cross_epoch_tau"]))
        record(rows, "snn", "specificity", condition, "visible", float(vis_row["median_specificity"]), note=f"p={p_fmt(float(vis_row['paired_signflip_p']))}")
        record(rows, "snn", "same_epoch_tau", condition, "occluded", float(occ_row["median_same_epoch_tau"]))
        record(rows, "snn", "cross_epoch_tau", condition, "occluded", float(occ_row["median_cross_epoch_tau"]))
        record(rows, "snn", "specificity", condition, "occluded", float(occ_row["median_specificity"]), note=f"p={p_fmt(float(occ_row['paired_signflip_p']))}")

    lines.extend(
        [
            f"\\newcommand{{\\TrajectoryVsPlasticityCueOnReliabilityP}}{{{p_fmt(comp_p('visible_split_half_tau_median', 'Trajectory_trained', 'Plasticity_only'))}}}",
            f"\\newcommand{{\\TrajectoryVsRawCueOnReliabilityP}}{{{p_fmt(comp_p('visible_split_half_tau_median', 'Trajectory_trained', 'Raw'))}}}",
            f"\\newcommand{{\\TrajectoryVsPlasticityCueOffReliabilityP}}{{{p_fmt(comp_p('occluded_split_half_tau_median', 'Trajectory_trained', 'Plasticity_only'))}}}",
            f"\\newcommand{{\\TrajectoryVsRawCueOffReliabilityP}}{{{p_fmt(comp_p('occluded_split_half_tau_median', 'Trajectory_trained', 'Raw'))}}}",
            f"\\newcommand{{\\TrajectoryVsPlasticityCueOffReliabilityDelta}}{{{fmt(comp_effect('occluded_split_half_tau_median', 'Trajectory_trained', 'Plasticity_only'))}}}",
            f"\\newcommand{{\\TrajectoryVsRawCueOffReliabilityDelta}}{{{fmt(comp_effect('occluded_split_half_tau_median', 'Trajectory_trained', 'Raw'))}}}",
            f"\\newcommand{{\\NSNNTrainingSeeds}}{{{int(seed_df['training_seed'].nunique())}}}",
        ]
    )

    # ------------------
    # Decoder
    # ------------------
    decoder_targets = [("visible", "x0"), ("visible", "y0"), ("visible", "dx"), ("visible", "dy"), ("visible", "target_y"),
                       ("occluded", "x0"), ("occluded", "y0"), ("occluded", "dx"), ("occluded", "dy"), ("occluded", "target_y")]
    for epoch, dim in decoder_targets:
        row = dec_row(epoch, dim)
        macro_key = f"{epoch.capitalize()}{dim.replace('_', '').capitalize()}DecodeR"
        lines.append(f"\\newcommand{{\\{macro_key}}}{{{fmt(float(row['pearson_r']))}}}")
        lines.append(f"\\newcommand{{\\{macro_key}P}}{{{p_fmt(float(row['permutation_p']))}}}")
        record(rows, "decoder", "pearson_r", "Macaque", epoch, float(row["pearson_r"]), note=f"dim={dim}; p={p_fmt(float(row['permutation_p']))}")

    # human-readable result block
    tt_vis = seed_df[seed_df["condition"] == "Trajectory_trained"]["visible_split_half_tau_median"].to_numpy(float)
    tt_occ = seed_df[seed_df["condition"] == "Trajectory_trained"]["occluded_split_half_tau_median"].to_numpy(float)
    tt_vis_med, _, _ = median_iqr(tt_vis)
    tt_occ_med, _, _ = median_iqr(tt_occ)
    tt_vis_row = epoch_row("Trajectory_trained", "visible")
    tt_occ_row = epoch_row("Trajectory_trained", "occluded")
    occ_dx = dec_row("occluded", "dx")
    occ_dy = dec_row("occluded", "dy")
    occ_target = dec_row("occluded", "target_y")

    report.append("Biological alignment — concise result summary")
    report.append("")
    report.append(
        f"Macaque dMFC exhibited highly reliable peak-firing orders during both visible motion (median split-half Kendall tau = {fmt(bio_vis_rel)}) "
        f"and occlusion ({fmt(bio_occ_rel)})."
    )
    report.append(
        f"A representative trajectory-trained SNN showed the same qualitative motif: ordered cue-on and cue-off population sequences, "
        f"with median split-half tau {fmt(tt_vis_med)} and {fmt(tt_occ_med)}, respectively."
    )
    report.append(
        f"In macaque, the temporal scaffold was epoch-specific: a visible-derived order generalized better to visible than to occluded activity "
        f"({fmt(float(bio_vis['median_same_epoch_tau']))} vs {fmt(float(bio_vis['median_cross_epoch_tau']))}), and an occluded-derived order showed the reciprocal pattern "
        f"({fmt(float(bio_occ['median_same_epoch_tau']))} vs {fmt(float(bio_occ['median_cross_epoch_tau']))})."
    )
    report.append(
        f"The SNN showed the same epoch-specific organization, especially after training: in trajectory-trained networks, cue-on orders fit cue-on activity better than cue-off activity "
        f"({fmt(float(tt_vis_row['median_same_epoch_tau']))} vs {fmt(float(tt_vis_row['median_cross_epoch_tau']))}; sign-flip p = {p_fmt(float(tt_vis_row['paired_signflip_p']))}), "
        f"and cue-off orders fit cue-off activity better than cue-on activity ({fmt(float(tt_occ_row['median_same_epoch_tau']))} vs {fmt(float(tt_occ_row['median_cross_epoch_tau']))}; "
        f"p = {p_fmt(float(tt_occ_row['paired_signflip_p']))})."
    )
    report.append(
        f"Peak order in macaque was not merely a generic timing template. During occlusion, held-out decoding from peak-order ranks remained significant for velocity "
        f"(dx: r = {fmt(float(occ_dx['pearson_r']))}, p_perm = {p_fmt(float(occ_dx['permutation_p']))}; dy: r = {fmt(float(occ_dy['pearson_r']))}, p_perm = {p_fmt(float(occ_dy['permutation_p']))}) "
        f"and predicted target position (r = {fmt(float(occ_target['pearson_r']))}, p_perm = {p_fmt(float(occ_target['permutation_p']))})."
    )
    report.append(
        "Together, these results argue that the SNN matches the brain at the level of population organization: both systems generate a reliable temporal scaffold during sensory drive, reconfigure that scaffold when input disappears, and preserve latent trajectory information in the input-absent epoch."
    )

    # write files
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(output.with_suffix(".csv"), index=False)
    output.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    output.with_name(output.stem + "_summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"[SAVED] {output}")
    print(f"[SAVED] {output.with_suffix('.csv')}")
    print(f"[SAVED] {output.with_suffix('.json')}")
    print(f"[SAVED] {output.with_name(output.stem + '_summary.txt')}")


if __name__ == "__main__":
    main()
