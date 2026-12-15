#!/usr/bin/env python3
"""Analyze fixed trajectory-locked continuation after averaging formal replays.

No neurons are selected separately by condition. Path masks, off-path masks,
trajectory positions, and forward/reverse templates are fixed a priori from the
stimulus geometry. Independent replay trials are averaged within each trained
network before metrics are computed; the training seed is the statistical unit.
"""
from __future__ import annotations

from pathlib import Path
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from control_analysis_utils import (
    bootstrap_median,
    load_pooled_single_trial,
    paired_signflip,
    parse_ints,
    prefix_mask_info,
)


def unit_centers(grid: int, pool: int) -> np.ndarray:
    pg = int(np.ceil(grid / pool))
    rows, cols = np.meshgrid(np.arange(pg), np.arange(pg), indexing="ij")
    return np.column_stack([(rows.ravel() + 0.5) * pool, (cols.ravel() + 0.5) * pool])


def torus_delta(points: np.ndarray, center: np.ndarray, grid: int) -> np.ndarray:
    delta = points - center[None, :]
    return (delta + grid / 2.0) % grid - grid / 2.0


def path_centers(n_positions: int, *, start: float = 25.0, step: float = 3.0) -> np.ndarray:
    position = np.arange(n_positions, dtype=float)
    return np.column_stack([start + step * position, start + step * position])


def fixed_masks(
    coordinates: np.ndarray,
    centers: np.ndarray,
    *,
    grid: int,
    path_radius: float,
    off_shift: float,
) -> Tuple[np.ndarray, np.ndarray]:
    perpendicular = np.asarray([1.0, -1.0]) / np.sqrt(2.0)
    path = np.zeros((len(centers), len(coordinates)), dtype=np.float32)
    off = np.zeros_like(path)
    for index, center in enumerate(centers):
        d = torus_delta(coordinates, center, grid)
        mask = np.linalg.norm(d, axis=1) <= path_radius
        path[index, mask] = 1.0 / max(int(mask.sum()), 1)
        off_masks = []
        for sign in (-1.0, 1.0):
            off_center = (center + sign * off_shift * perpendicular) % grid
            off_d = torus_delta(coordinates, off_center, grid)
            off_masks.append(np.linalg.norm(off_d, axis=1) <= path_radius)
        for mask_off in off_masks:
            off[index, mask_off] += 0.5 / max(int(mask_off.sum()), 1)
    return path, off


def fixed_trajectory_metrics(
    activity: np.ndarray,
    cfg: Dict,
    prefix: int,
    *,
    pool: int,
    bin_steps: int,
    path_radius: float,
    off_shift: float,
) -> Dict[str, float]:
    grid = int(cfg.get("grid_size", 250))
    visible, hidden, position_index, n_positions = prefix_mask_info(cfg, prefix, bin_steps=bin_steps)
    coordinates = unit_centers(grid, pool)
    centers = path_centers(n_positions)
    path_mask, off_mask = fixed_masks(
        coordinates, centers, grid=grid, path_radius=path_radius, off_shift=off_shift
    )
    path_profile = path_mask @ activity
    off_profile = off_mask @ activity
    time = np.arange(activity.shape[1])
    expected_path = path_profile[position_index, time]
    expected_off = off_profile[position_index, time]
    expected_difference = expected_path - expected_off
    expected_selectivity = expected_difference / (expected_path + expected_off + 1e-6)

    hidden_time = np.flatnonzero(hidden)
    hidden_positions = np.unique(position_index[hidden])
    evidence = path_profile[hidden_positions][:, hidden] - off_profile[hidden_positions][:, hidden]
    positive = np.maximum(evidence, 0.0)
    weights = positive.sum(axis=0)
    decoded = np.full(len(hidden_time), np.nan, dtype=float)
    valid = weights > 0
    if np.any(valid):
        decoded[valid] = (
            hidden_positions[:, None] * positive[:, valid]
        ).sum(axis=0) / weights[valid]
    expected_position = position_index[hidden].astype(float)
    valid_tau = np.isfinite(decoded)
    tracking_tau = (
        float(kendalltau(expected_position[valid_tau], decoded[valid_tau], variant="b").statistic)
        if np.sum(valid_tau) >= 5 else np.nan
    )

    # Forward-vs-reverse contrast uses fixed path-position templates. It does not
    # select neurons or peak times from either condition.
    lookup = {int(position): idx for idx, position in enumerate(hidden_positions)}
    forward_values = []
    reverse_values = []
    reversed_positions = hidden_positions[::-1]
    for local_t, expected in enumerate(position_index[hidden]):
        forward_values.append(evidence[lookup[int(expected)], local_t])
        reverse_position = int(reversed_positions[min(local_t, len(reversed_positions) - 1)])
        reverse_values.append(evidence[lookup[reverse_position], local_t])
    forward_minus_reverse = float(np.nanmean(np.asarray(forward_values) - np.asarray(reverse_values)))

    late_count = max(1, int(np.ceil(len(hidden_time) / 3.0)))
    late = hidden_time[-late_count:]
    return {
        "cue_on_path_activity": float(np.nanmean(expected_path[visible])),
        "cue_on_path_minus_offpath": float(np.nanmean(expected_difference[visible])),
        "cue_on_trajectory_selectivity": float(np.nanmean(expected_selectivity[visible])),
        "cue_off_path_activity": float(np.nanmean(expected_path[hidden])),
        "cue_off_offpath_activity": float(np.nanmean(expected_off[hidden])),
        "cue_off_path_minus_offpath": float(np.nanmean(expected_difference[hidden])),
        "cue_off_trajectory_selectivity": float(np.nanmean(expected_selectivity[hidden])),
        "cue_off_late_trajectory_selectivity": float(np.nanmean(expected_selectivity[late])),
        "cue_off_positive_path_fraction": float(np.mean(expected_difference[hidden] > 0.0)),
        "cue_off_position_tracking_tau": tracking_tau,
        "cue_off_forward_minus_reverse": forward_minus_reverse,
        "n_replays_averaged": np.nan,
    }


def paths(root: Path, seed: int, condition: str, prefix: int, replay: int):
    directory = root / f"Seed{seed}" / condition / "control_data"
    suffix = f"_prefix{prefix}_rp{replay}"
    return directory / f"summary{suffix}.pt", directory / f"Spikes{suffix}.bin"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2] / "results"))
    parser.add_argument("--outdir", default=str(Path(__file__).resolve().parents[2] / "results/post_offset_silencing_v3"))
    parser.add_argument("--seeds", default="0-49")
    parser.add_argument("--conditions", default="Trajectory_trained_postoffset_intact_v3,Trajectory_trained_postoffset_silenced_v3")
    parser.add_argument("--prefix", type=int, default=2)
    parser.add_argument("--formal-replays", default="10000-10004")
    parser.add_argument("--pool-size", type=int, default=5)
    parser.add_argument("--bin-steps", type=int, default=20)
    parser.add_argument("--path-radius", type=float, default=8.0)
    parser.add_argument("--off-shift", type=float, default=35.0)
    parser.add_argument("--qc-csv", default="", help="QC table containing formal_rate_match_pass")
    parser.add_argument("--include-all-seeds", action="store_true", help="Ignore formal QC and analyze every requested seed")
    args = parser.parse_args()

    root = Path(args.results_root)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    conditions = [x.strip() for x in args.conditions.split(",") if x.strip()]
    replays = parse_ints(args.formal_replays)
    if len(conditions) != 2 or len(replays) < 2:
        raise ValueError("exactly two conditions and at least two formal replays are required")

    requested_seeds = parse_ints(args.seeds)
    included_seeds = requested_seeds
    qc_path = Path(args.qc_csv) if args.qc_csv else out / "rate_match_qc_by_seed.csv"
    if not args.include_all_seeds:
        if not qc_path.exists():
            raise FileNotFoundError(f"missing QC table required for formal-pass filtering: {qc_path}")
        qc = pd.read_csv(qc_path)
        if "formal_rate_match_pass" not in qc.columns:
            raise KeyError(f"formal_rate_match_pass missing from {qc_path}")
        flag = qc["formal_rate_match_pass"]
        if flag.dtype == object:
            flag = flag.astype(str).str.lower().isin(["true", "1", "yes"])
        else:
            flag = flag.astype(bool)
        passed = set(qc.loc[flag, "training_seed"].astype(int))
        included_seeds = [seed for seed in requested_seeds if seed in passed]
        if not included_seeds:
            raise RuntimeError("no requested seeds passed formal rate-matching QC")
        excluded = [seed for seed in requested_seeds if seed not in passed]
        pd.DataFrame({"training_seed": included_seeds}).to_csv(out / "analysis_included_seeds.csv", index=False)
        pd.DataFrame({"training_seed": excluded}).to_csv(out / "analysis_excluded_seeds.csv", index=False)
        print(f"[FILTER] formal rate-match pass: {len(included_seeds)}/{len(requested_seeds)} seeds", flush=True)

    rows: List[Dict] = []
    for seed in included_seeds:
        for condition in conditions:
            activities = []
            cfg_ref = None
            for replay in replays:
                summary, spikes = paths(root, seed, condition, args.prefix, replay)
                if not summary.exists() or not spikes.exists():
                    raise FileNotFoundError(f"missing Seed{seed} {condition} rp{replay}")
                activity, cfg = load_pooled_single_trial(
                    summary, spikes, pool_size=args.pool_size, bin_steps=args.bin_steps
                )
                activities.append(activity)
                cfg_ref = cfg
            average_activity = np.mean(np.stack(activities), axis=0)
            metrics = fixed_trajectory_metrics(
                average_activity, cfg_ref, args.prefix,
                pool=args.pool_size, bin_steps=args.bin_steps,
                path_radius=args.path_radius, off_shift=args.off_shift,
            )
            metrics["n_replays_averaged"] = len(replays)
            rows.append({
                "training_seed": seed,
                "condition": condition,
                "prefix": args.prefix,
                **metrics,
            })

    seed_df = pd.DataFrame(rows)
    seed_df.to_csv(out / "silencing_completion_by_seed.csv", index=False)
    stats = []
    metrics = [
        "cue_on_path_activity",
        "cue_on_trajectory_selectivity",
        "cue_off_path_minus_offpath",
        "cue_off_trajectory_selectivity",
        "cue_off_late_trajectory_selectivity",
        "cue_off_positive_path_fraction",
        "cue_off_position_tracking_tau",
        "cue_off_forward_minus_reverse",
    ]
    for index, metric in enumerate(metrics):
        pivot = seed_df.pivot(index="training_seed", columns="condition", values=metric)
        paired = pivot[conditions].dropna()
        difference = paired[conditions[0]].to_numpy(float) - paired[conditions[1]].to_numpy(float)
        median, low, high = bootstrap_median(difference, seed=1000 + index)
        stats.append({
            "metric": metric,
            "condition_a": conditions[0],
            "condition_b": conditions[1],
            "n": len(difference),
            "median_a_minus_b": median,
            "ci_low": low,
            "ci_high": high,
            "p_signflip_greater": paired_signflip(difference, seed=2000 + index, alternative="greater"),
            "fraction_a_greater_b": float(np.mean(difference > 0.0)),
        })
    pd.DataFrame(stats).to_csv(out / "silencing_completion_stats.csv", index=False)
    print(pd.DataFrame(stats).to_string(index=False), flush=True)
    print(f"[DONE] {out}", flush=True)


if __name__ == "__main__":
    main()
