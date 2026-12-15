#!/usr/bin/env python3
"""Analyze peak-firing order in all three circuit conditions.

Neuron orders are estimated only within a fixed
training_seed x condition x prefix circuit across replay initializations.
Different training seeds are compared only through scalar summary statistics.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from peak_order_core import (
    analyze_phase,
    build_X_for_group_cached,
    compare_orders,
    condition_kendall_scores,
    make_prefix_masks,
    mean_condition_kendall_fast,
    plot_k_curve,
    zscore_by_unit,
)
from pipeline_utils import (
    bootstrap_ci,
    condition_similarity_matrix,
    cross_validated_epoch_transfer,
    ensure_dir,
    holm_adjust,
    paired_signflip_p,
    parse_int_list,
    parse_str_list,
    replay_dir,
    row_normalize,
    select_example_index,
    write_json,
)


CONDITION_ORDER = ["Raw", "Plasticity_only", "Trajectory_trained"]


def group_output_dir(root: Path, seed: int, condition: str, prefix: int) -> Path:
    return root / "groups" / f"Seed{seed}_{condition}_prefix{prefix}"


def group_is_complete(path: Path, args: argparse.Namespace) -> bool:
    if args.overwrite or not path.exists():
        return False
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    required = [
        "visible_sequence_detected",
        "occluded_sequence_detected",
        "n_replay_seeds",
        "replay_rounds_per_seed",
    ]
    return (
        all(key in old for key in required)
        and int(old["n_replay_seeds"]) == len(parse_int_list(args.replay_seeds))
        and int(old["replay_rounds_per_seed"]) == int(args.expected_rounds)
    )


def empty_phase_arrays(n_conditions: int, n_units: int) -> Dict[str, np.ndarray]:
    return {
        "order": np.array([], dtype=np.int32),
        "peak_tau": np.full((n_conditions, n_units), np.nan, dtype=np.float32),
        "ranks": np.full((n_conditions, n_units), np.nan, dtype=np.float32),
        "split_taus": np.array([], dtype=np.float32),
        "k_grid": np.array([], dtype=np.int32),
        "mean_tau": np.array([], dtype=np.float32),
        "sem_tau": np.array([], dtype=np.float32),
        "candidates": np.array([], dtype=np.int32),
    }


def normalize_phase_result(phase: Dict, n_conditions: int, n_units: int) -> Dict:
    defaults = empty_phase_arrays(n_conditions, n_units)
    out = dict(defaults)
    out.update(phase)
    out["order"] = np.asarray(out.get("order", []), dtype=np.int32)
    out["peak_tau"] = np.asarray(out.get("peak_tau", defaults["peak_tau"]), dtype=np.float32)
    out["ranks"] = np.asarray(out.get("ranks", defaults["ranks"]), dtype=np.float32)
    out["split_taus"] = np.asarray(out.get("split_taus", []), dtype=np.float32)
    out["candidates"] = np.asarray(out.get("candidates", []), dtype=np.int32)
    return out


def process_group(args_dict: Dict, training_seed: int, condition: str, prefix: int) -> Dict:
    args = argparse.Namespace(**args_dict)
    out_root = Path(args.outdir)
    group_out = ensure_dir(group_output_dir(out_root, training_seed, condition, prefix))
    summary_path = group_out / "summary.json"
    if group_is_complete(summary_path, args):
        old = json.loads(summary_path.read_text(encoding="utf-8"))
        old["loaded_existing"] = True
        return old

    replay_root = replay_dir(
        Path(args.results_root),
        training_seed,
        condition,
        layout="current",
        replay_subdir=args.replay_subdir,
    )
    replay_seeds = parse_int_list(args.replay_seeds)
    if len(replay_seeds) < args.min_replay_seeds:
        raise ValueError(
            f"Requested {len(replay_seeds)} replay seeds; need >= {args.min_replay_seeds}"
        )

    cache_dir = Path(args.cache_dir) if args.cache_dir else out_root / "X_cache"
    x_counts, meta = build_X_for_group_cached(
        replay_root,
        seed=training_seed,
        model=condition,
        prefix=prefix,
        replay_seeds=replay_seeds,
        pool_size=args.pool_size,
        bin_steps=args.bin_steps,
        phase_dur=args.phase_dur,
        cache_dir=cache_dir,
        use_cache=not args.no_cache,
        overwrite_cache=args.overwrite_cache,
    )
    if int(meta["rounds"]) != int(args.expected_rounds):
        raise RuntimeError(
            f"Seed{training_seed} {condition} prefix{prefix}: "
            f"found {meta['rounds']} rounds/replay, expected {args.expected_rounds}"
        )
    if int(x_counts.shape[0]) != len(replay_seeds):
        raise RuntimeError(
            f"Seed{training_seed} {condition} prefix{prefix}: loaded {x_counts.shape[0]} "
            f"of {len(replay_seeds)} requested replay files"
        )

    mask_vis, mask_occ, mask_info = make_prefix_masks(
        x_counts.shape[0],
        x_counts.shape[2],
        prefix=prefix,
        input_cycle=meta["input_cycle"],
        phase_dur=args.phase_dur,
        bin_steps=args.bin_steps,
        n_segments=args.n_segments,
    )
    common = dict(
        alpha=args.alpha,
        n_perm=args.n_perm,
        min_valid_frac=args.min_valid_frac,
        use_fdr=True,
        smooth_sigma=args.smooth_sigma,
        edge_exclude_bins=args.edge_exclude_bins,
        min_peak_count=args.min_peak_count,
        k_min=args.k_min,
        k_step=args.k_step,
        max_k=args.max_k,
        tau_threshold=args.tau_threshold,
        n_splits=args.n_splits,
        n_shuffle=args.n_shuffle,
    )
    condition_offset = CONDITION_ORDER.index(condition) * 10_000_000
    base_seed = args.seed + condition_offset + 100003 * training_seed + 1009 * prefix
    visible = normalize_phase_result(
        analyze_phase(x_counts, mask_vis, phase_name="visible", seed=base_seed, **common),
        x_counts.shape[0],
        x_counts.shape[1],
    )
    occluded = normalize_phase_result(
        analyze_phase(x_counts, mask_occ, phase_name="occluded", seed=base_seed + 500000, **common),
        x_counts.shape[0],
        x_counts.shape[1],
    )
    vis_ok = bool(visible.get("ok", False) and len(visible["order"]) >= 3)
    occ_ok = bool(occluded.get("ok", False) and len(occluded["order"]) >= 3)

    order_tau = np.nan
    jaccard = np.nan
    vis_on_occ = np.nan
    occ_on_vis = np.nan
    common_units = np.array([], dtype=np.int32)
    if vis_ok and occ_ok:
        order_tau, common_units = compare_orders(
            visible["order"], occluded["order"], x_counts.shape[1]
        )
        union = np.union1d(visible["order"], occluded["order"])
        jaccard = float(len(common_units) / len(union)) if len(union) else np.nan
        vis_on_occ = mean_condition_kendall_fast(occluded["peak_tau"], visible["order"])
        occ_on_vis = mean_condition_kendall_fast(visible["peak_tau"], occluded["order"])

    transfer = pd.DataFrame(
        columns=["split", "source_epoch", "same_epoch_tau", "cross_epoch_tau", "specificity"]
    )
    transfer_medians = {
        "visible_same_epoch_cv_tau": np.nan,
        "visible_cross_epoch_cv_tau": np.nan,
        "visible_epoch_specificity": np.nan,
        "occluded_same_epoch_cv_tau": np.nan,
        "occluded_cross_epoch_cv_tau": np.nan,
        "occluded_epoch_specificity": np.nan,
    }
    if vis_ok and occ_ok:
        transfer = cross_validated_epoch_transfer(
            visible["ranks"],
            visible["peak_tau"],
            visible["order"],
            occluded["ranks"],
            occluded["peak_tau"],
            occluded["order"],
            n_splits=args.n_splits,
            seed=base_seed + 800000,
        )
        transfer["source_epoch"] = transfer["source_epoch"].replace(
            {"a": "visible", "b": "occluded"}
        )
        for epoch, frame in transfer.groupby("source_epoch"):
            transfer_medians[f"{epoch}_same_epoch_cv_tau"] = float(
                np.nanmedian(frame["same_epoch_tau"])
            )
            transfer_medians[f"{epoch}_cross_epoch_cv_tau"] = float(
                np.nanmedian(frame["cross_epoch_tau"])
            )
            transfer_medians[f"{epoch}_epoch_specificity"] = float(
                np.nanmedian(frame["specificity"])
            )
    transfer.insert(0, "prefix", prefix)
    transfer.insert(0, "condition", condition)
    transfer.insert(0, "training_seed", training_seed)
    transfer.to_csv(group_out / "cross_epoch_transfer_splits.csv", index=False)

    sim_vis = (
        condition_similarity_matrix(visible["ranks"], visible["order"])
        if vis_ok
        else np.empty((0, 0), dtype=np.float32)
    )
    sim_occ = (
        condition_similarity_matrix(occluded["ranks"], occluded["order"])
        if occ_ok
        else np.empty((0, 0), dtype=np.float32)
    )

    example_replay_index = 0
    example_replay_seed = int(meta["replay_seeds_used"][0])
    example_vis = np.empty((0, 0), dtype=np.float32)
    example_occ = np.empty((0, 0), dtype=np.float32)
    if vis_ok and occ_ok:
        joint_scores = np.nanmean(
            np.column_stack(
                [
                    condition_kendall_scores(visible["peak_tau"], visible["order"]),
                    condition_kendall_scores(occluded["peak_tau"], occluded["order"]),
                ]
            ),
            axis=1,
        )
        example_replay_index = select_example_index(joint_scores, args.example_replay_mode)
        example_replay_seed = int(meta["replay_seeds_used"][example_replay_index])
        x_plot = zscore_by_unit(x_counts)
        vis_bins = np.where(mask_vis[example_replay_index])[0]
        occ_bins = np.where(mask_occ[example_replay_index])[0]
        example_vis = row_normalize(
            x_plot[example_replay_index][visible["order"]][:, vis_bins]
        )
        example_occ = row_normalize(
            x_plot[example_replay_index][occluded["order"]][:, occ_bins]
        )

    np.savez_compressed(
        group_out / "peak_order_results.npz",
        replay_seeds=np.asarray(meta["replay_seeds_used"], dtype=np.int32),
        order_visible=visible["order"],
        order_occluded=occluded["order"],
        peak_tau_visible=visible["peak_tau"],
        peak_tau_occluded=occluded["peak_tau"],
        ranks_visible=visible["ranks"],
        ranks_occluded=occluded["ranks"],
        split_taus_visible=visible["split_taus"],
        split_taus_occluded=occluded["split_taus"],
        similarity_visible=sim_vis,
        similarity_occluded=sim_occ,
        example_replay_index=np.array(example_replay_index, dtype=np.int32),
        example_replay_seed=np.array(example_replay_seed, dtype=np.int32),
        example_visible=example_vis,
        example_occluded=example_occ,
        common_units=common_units,
    )
    if vis_ok:
        plot_k_curve(visible, out_png=group_out / "visible_k_curve.png", title=f"{condition}: cue on")
    if occ_ok:
        plot_k_curve(occluded, out_png=group_out / "occluded_k_curve.png", title=f"{condition}: cue off")

    summary = {
        "training_seed": int(training_seed),
        "condition": condition,
        "prefix": int(prefix),
        "replay_root": str(replay_root),
        "n_replay_seeds": int(x_counts.shape[0]),
        "replay_rounds_per_seed": int(meta["rounds"]),
        "n_pooled_units": int(x_counts.shape[1]),
        "visible_bins": int(mask_info["visible_bins"]),
        "occluded_bins": int(mask_info["occluded_bins"]),
        "visible_sequence_detected": vis_ok,
        "occluded_sequence_detected": occ_ok,
        "visible_failure_reason": str(visible.get("reason", "")),
        "occluded_failure_reason": str(occluded.get("reason", "")),
        "visible_n_candidates": int(len(visible["candidates"])),
        "occluded_n_candidates": int(len(occluded["candidates"])),
        "visible_k_selected": int(visible.get("k_selected", 0)),
        "occluded_k_selected": int(occluded.get("k_selected", 0)),
        "visible_selected_cv_tau": float(visible.get("selected_cv_tau", np.nan)),
        "occluded_selected_cv_tau": float(occluded.get("selected_cv_tau", np.nan)),
        "visible_split_half_tau_median": float(visible.get("split_tau_median", np.nan)),
        "occluded_split_half_tau_median": float(occluded.get("split_tau_median", np.nan)),
        "visible_order_shuffle_p": float(visible.get("p_order", np.nan)),
        "occluded_order_shuffle_p": float(occluded.get("p_order", np.nan)),
        "visible_order_on_occluded_tau": float(vis_on_occ),
        "occluded_order_on_visible_tau": float(occ_on_vis),
        "visible_occluded_common_order_tau": float(order_tau),
        "visible_occluded_jaccard": float(jaccard),
        "n_common_units": int(len(common_units)),
        "visible_passed_tau_threshold": bool(visible.get("passed_tau_threshold", False)),
        "occluded_passed_tau_threshold": bool(occluded.get("passed_tau_threshold", False)),
        "example_replay_seed": example_replay_seed,
        **transfer_medians,
        "analysis_axis": (
            "Peak order is estimated within one fixed training_seed x condition x prefix "
            "circuit across replay initializations. Different training seeds are never pooled "
            "at the neuronal-order level."
        ),
    }
    write_json(summary_path, summary)
    print(
        f"[SNN] Seed{training_seed} {condition} prefix{prefix}: "
        f"detected={vis_ok}/{occ_ok}; "
        f"split={summary['visible_split_half_tau_median']:.3f}/"
        f"{summary['occluded_split_half_tau_median']:.3f}",
        flush=True,
    )
    return summary


def aggregate_seed_level(group_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "visible_selected_cv_tau",
        "occluded_selected_cv_tau",
        "visible_split_half_tau_median",
        "occluded_split_half_tau_median",
        "visible_order_on_occluded_tau",
        "occluded_order_on_visible_tau",
        "visible_same_epoch_cv_tau",
        "visible_cross_epoch_cv_tau",
        "visible_epoch_specificity",
        "occluded_same_epoch_cv_tau",
        "occluded_cross_epoch_cv_tau",
        "occluded_epoch_specificity",
        "visible_occluded_common_order_tau",
        "visible_occluded_jaccard",
        "visible_k_selected",
        "occluded_k_selected",
    ]
    bool_cols = [
        "visible_sequence_detected",
        "occluded_sequence_detected",
        "visible_passed_tau_threshold",
        "occluded_passed_tau_threshold",
    ]
    rows: List[Dict] = []
    for (seed, condition), frame in group_df.groupby(["training_seed", "condition"]):
        row: Dict = {
            "training_seed": int(seed),
            "condition": condition,
            "n_prefixes": int(len(frame)),
        }
        for col in metric_cols:
            row[col] = float(np.nanmean(frame[col].to_numpy(float))) if col in frame else np.nan
        for col in bool_cols:
            row[f"{col}_fraction"] = float(np.mean(frame[col].astype(bool)))
        rows.append(row)
    return pd.DataFrame(rows)


def condition_descriptives(seed_df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    metrics = [
        "visible_split_half_tau_median",
        "occluded_split_half_tau_median",
        "visible_epoch_specificity",
        "occluded_epoch_specificity",
        "visible_selected_cv_tau",
        "occluded_selected_cv_tau",
    ]
    rows: List[Dict] = []
    for condition in CONDITION_ORDER:
        frame = seed_df[seed_df["condition"] == condition]
        for metric in metrics:
            values = frame[metric].to_numpy(float)
            center, lo, hi = bootstrap_ci(values, n_boot=args.bootstrap, seed=args.seed + len(rows))
            rows.append(
                {
                    "condition": condition,
                    "metric": metric,
                    "n_finite": int(np.isfinite(values).sum()),
                    "median": center,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
        rows.extend(
            [
                {
                    "condition": condition,
                    "metric": "visible_detection_fraction",
                    "n_finite": int(len(frame)),
                    "median": float(frame["visible_sequence_detected_fraction"].mean()),
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                },
                {
                    "condition": condition,
                    "metric": "occluded_detection_fraction",
                    "n_finite": int(len(frame)),
                    "median": float(frame["occluded_sequence_detected_fraction"].mean()),
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                },
            ]
        )
    return pd.DataFrame(rows)


def condition_comparison_stats(seed_df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "visible_split_half_tau_median",
        "occluded_split_half_tau_median",
        "visible_epoch_specificity",
        "occluded_epoch_specificity",
        "visible_selected_cv_tau",
        "occluded_selected_cv_tau",
    ]
    rows: List[Dict] = []
    pairs = [
        ("Trajectory_trained", "Plasticity_only"),
        ("Trajectory_trained", "Raw"),
        ("Plasticity_only", "Raw"),
    ]
    for metric in metrics:
        pivot = seed_df.pivot(index="training_seed", columns="condition", values=metric)
        complete = pivot.reindex(columns=CONDITION_ORDER).dropna()
        if len(complete) >= 3:
            stat, p = friedmanchisquare(
                complete["Raw"],
                complete["Plasticity_only"],
                complete["Trajectory_trained"],
            )
            rows.append(
                {
                    "metric": metric,
                    "test": "Friedman",
                    "condition_a": "all",
                    "condition_b": "all",
                    "n": int(len(complete)),
                    "statistic": float(stat),
                    "pvalue": float(p),
                    "p_holm": float(p),
                    "median_difference": np.nan,
                    "n_positive": np.nan,
                }
            )
        pair_rows: List[Dict] = []
        for a, b in pairs:
            pair = pivot[[a, b]].dropna()
            if len(pair) < 2:
                pvalue = statistic = np.nan
            else:
                diff = pair[a].to_numpy(float) - pair[b].to_numpy(float)
                try:
                    res = wilcoxon(pair[a], pair[b], alternative="two-sided", zero_method="wilcox")
                    statistic, pvalue = float(res.statistic), float(res.pvalue)
                except ValueError:
                    statistic, pvalue = np.nan, 1.0
                pair_rows.append(
                    {
                        "metric": metric,
                        "test": "paired Wilcoxon",
                        "condition_a": a,
                        "condition_b": b,
                        "n": int(len(pair)),
                        "statistic": statistic,
                        "pvalue": pvalue,
                        "median_difference": float(np.nanmedian(diff)),
                        "n_positive": int(np.sum(diff > 0)),
                    }
                )
        adjusted = holm_adjust([row["pvalue"] for row in pair_rows])
        for row, p_holm in zip(pair_rows, adjusted):
            row["p_holm"] = float(p_holm)
            rows.append(row)
    return pd.DataFrame(rows)


def epoch_specificity_stats(seed_df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows: List[Dict] = []
    for condition in CONDITION_ORDER:
        frame = seed_df[seed_df["condition"] == condition]
        for epoch in ["visible", "occluded"]:
            same = frame[f"{epoch}_same_epoch_cv_tau"].to_numpy(float)
            cross = frame[f"{epoch}_cross_epoch_cv_tau"].to_numpy(float)
            diff = same - cross
            center, lo, hi = bootstrap_ci(diff, n_boot=args.bootstrap, seed=args.seed + len(rows))
            rows.append(
                {
                    "condition": condition,
                    "source_epoch": epoch,
                    "n_training_seeds": int(np.isfinite(diff).sum()),
                    "median_same_epoch_tau": float(np.nanmedian(same)),
                    "median_cross_epoch_tau": float(np.nanmedian(cross)),
                    "median_specificity": center,
                    "specificity_ci_low": lo,
                    "specificity_ci_high": hi,
                    "paired_signflip_p": paired_signflip_p(
                        diff, alternative="greater", seed=args.seed + 100 + len(rows)
                    ),
                }
            )
    return pd.DataFrame(rows)




def _order_span_score(peak_tau: np.ndarray, order: np.ndarray) -> float:
    """Score how well a detected order spans normalized time from 0 to 1.

    Higher is better. The score rewards both overall coverage and use of the
    early/late parts of the normalized peak-time axis, so representative figures
    are less likely to collapse into a narrow temporal band.
    """
    order = np.asarray(order, dtype=int)
    if len(order) < 3:
        return float('-inf')
    values = np.asarray(peak_tau, dtype=float)[:, order]
    mean_peak = np.nanmean(values, axis=0)
    mean_peak = mean_peak[np.isfinite(mean_peak)]
    if len(mean_peak) < 3:
        return float('-inf')
    lo = float(np.nanmin(mean_peak))
    hi = float(np.nanmax(mean_peak))
    span = max(0.0, min(1.0, hi - lo))
    edge_bonus = max(0.0, 1.0 - 0.5 * (abs(lo - 0.0) + abs(hi - 1.0)))
    coverage = 0.5 * (span + edge_bonus)
    return coverage


def _group_figure_score(group_npz: Path, reliability: float) -> float:
    data = np.load(group_npz, allow_pickle=False)
    vis_score = _order_span_score(data['peak_tau_visible'], data['order_visible'])
    occ_score = _order_span_score(data['peak_tau_occluded'], data['order_occluded'])
    if not np.isfinite(vis_score) or not np.isfinite(occ_score):
        return float('-inf')
    # Keep reliability as the primary term, and use span coverage to break ties
    # in favor of visually informative examples.
    return 10.0 * float(reliability) + 0.5 * (vis_score + occ_score)

def save_representative_groups(out: Path, summaries: pd.DataFrame, args: argparse.Namespace) -> None:
    for condition in CONDITION_ORDER:
        target = summaries[summaries["condition"] == condition].copy()
        passed = target[
            target["visible_sequence_detected"].astype(bool)
            & target["occluded_sequence_detected"].astype(bool)
        ].copy()
        if not passed.empty:
            target = passed
        if target.empty:
            continue
        target["joint_reliability"] = target[
            ["visible_split_half_tau_median", "occluded_split_half_tau_median"]
        ].mean(axis=1)

        scored_rows = []
        for _, row in target.iterrows():
            group_dir = group_output_dir(out, int(row["training_seed"]), condition, int(row["prefix"]))
            npz_path = group_dir / "peak_order_results.npz"
            if not npz_path.exists():
                continue
            score = _group_figure_score(npz_path, float(row["joint_reliability"]))
            scored_rows.append((score, row))
        if not scored_rows:
            continue

        scored_rows.sort(key=lambda x: x[0], reverse=True)
        row = scored_rows[0][1]
        group_dir = group_output_dir(out, int(row["training_seed"]), condition, int(row["prefix"]))
        data = np.load(group_dir / "peak_order_results.npz", allow_pickle=False)
        safe = condition.lower()
        np.savez_compressed(
            out / f"snn_representative_{safe}.npz",
            training_seed=np.array(int(row["training_seed"]), dtype=np.int32),
            condition=np.array(condition, dtype="U32"),
            prefix=np.array(int(row["prefix"]), dtype=np.int16),
            example_replay_seed=data["example_replay_seed"],
            example_visible=data["example_visible"],
            example_occluded=data["example_occluded"],
            peak_tau_visible=data["peak_tau_visible"],
            peak_tau_occluded=data["peak_tau_occluded"],
            order_visible=data["order_visible"],
            order_occluded=data["order_occluded"],
        )



def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze the final three-condition SNN prefix dataset")
    parser.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2] / "results"))
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--replay-subdir", default="decoder_data")
    parser.add_argument("--training-seeds", default="0-49")
    parser.add_argument("--conditions", default=",".join(CONDITION_ORDER))
    parser.add_argument("--prefixes", default="1,2,3,4")
    parser.add_argument("--replay-seeds", default="10000-10019")
    parser.add_argument("--expected-rounds", type=int, default=20)
    parser.add_argument("--min-replay-seeds", type=int, default=20)
    parser.add_argument("--pool-size", type=int, default=5)
    parser.add_argument("--bin-steps", type=int, default=20)
    parser.add_argument("--phase-dur", type=int, default=20)
    parser.add_argument("--n-segments", type=int, default=5)
    parser.add_argument("--smooth-sigma", type=float, default=0.0)
    parser.add_argument("--edge-exclude-bins", type=int, default=0)
    parser.add_argument("--min-peak-count", type=float, default=0.02)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--n-perm", type=int, default=200)
    parser.add_argument("--min-valid-frac", type=float, default=0.80)
    parser.add_argument("--tau-threshold", type=float, default=0.8)
    parser.add_argument("--k-min", type=int, default=50)
    parser.add_argument("--k-step", type=int, default=10)
    parser.add_argument("--max-k", type=int, default=500)
    parser.add_argument("--n-splits", type=int, default=200)
    parser.add_argument("--n-shuffle", type=int, default=200)
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--example-replay-mode", choices=["median", "strongest"], default="median")
    parser.add_argument("--example-group-mode", choices=["median", "strongest"], default="median")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    conditions = parse_str_list(args.conditions)
    if conditions != CONDITION_ORDER:
        raise ValueError(f"Use conditions in this order: {','.join(CONDITION_ORDER)}")
    if len(parse_int_list(args.replay_seeds)) != 20:
        print("[WARN] final design specifies exactly 20 replay seeds", flush=True)

    out = ensure_dir(args.outdir)
    tasks = [
        (seed, condition, prefix)
        for condition in conditions
        for seed in parse_int_list(args.training_seeds)
        for prefix in parse_int_list(args.prefixes)
    ]
    payload = vars(args).copy()
    summaries: List[Dict] = []
    errors: List[Dict] = []
    if args.n_jobs <= 1:
        for seed, condition, prefix in tasks:
            try:
                summaries.append(process_group(payload, seed, condition, prefix))
            except Exception as exc:
                errors.append(
                    {
                        "training_seed": seed,
                        "condition": condition,
                        "prefix": prefix,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    else:
        with ThreadPoolExecutor(max_workers=args.n_jobs) as executor:
            futures = {
                executor.submit(process_group, payload, seed, condition, prefix): (seed, condition, prefix)
                for seed, condition, prefix in tasks
            }
            for index, future in enumerate(as_completed(futures), 1):
                seed, condition, prefix = futures[future]
                try:
                    summaries.append(future.result())
                except Exception as exc:
                    errors.append(
                        {
                            "training_seed": seed,
                            "condition": condition,
                            "prefix": prefix,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    print(f"[ERROR] Seed{seed} {condition} prefix{prefix}: {exc}", flush=True)
                print(f"[GROUP {index}/{len(futures)}]", flush=True)

    pd.DataFrame(errors).to_csv(out / "snn_analysis_errors.csv", index=False)
    if errors:
        raise RuntimeError(
            f"{len(errors)} SNN groups failed. See {out / 'snn_analysis_errors.csv'}; "
            "the final figure was not generated from an incomplete design."
        )
    group_df = pd.DataFrame(summaries).sort_values(["condition", "training_seed", "prefix"])
    group_df.to_csv(out / "snn_summary_by_network_prefix.csv", index=False)
    seed_df = aggregate_seed_level(group_df).sort_values(["condition", "training_seed"])
    seed_df.to_csv(out / "snn_summary_by_training_seed.csv", index=False)
    condition_descriptives(seed_df, args).to_csv(out / "snn_condition_summary.csv", index=False)
    condition_comparison_stats(seed_df).to_csv(out / "snn_condition_comparison_stats.csv", index=False)
    epoch_specificity_stats(seed_df, args).to_csv(out / "snn_epoch_specificity_stats.csv", index=False)
    save_representative_groups(out, group_df, args)

    write_json(
        out / "snn_analysis_manifest.json",
        {
            "results_root": args.results_root,
            "training_seeds": parse_int_list(args.training_seeds),
            "conditions": conditions,
            "prefixes": parse_int_list(args.prefixes),
            "replay_seeds": parse_int_list(args.replay_seeds),
            "rounds_per_replay": args.expected_rounds,
            "statistical_unit": "training_seed after averaging the four prefixes",
            "order_estimation_rule": (
                "Never combine neuronal orders across training seeds. Each fixed training_seed x "
                "condition x prefix group is analyzed across its 20 replay initializations."
            ),
        },
    )
    print(f"[SAVED] {out}", flush=True)


if __name__ == "__main__":
    main()
