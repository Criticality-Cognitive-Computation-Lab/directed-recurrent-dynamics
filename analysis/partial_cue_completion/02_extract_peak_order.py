#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from completion_utils import (
    CONDITION_ORDER,
    discover_training_seeds,
    load_summary_config,
    make_prefix_masks_1d,
    parse_int_list,
    parse_str_list,
    pooled_unit_coordinates,
    replay_paths,
    resolve_replay_seeds,
    select_split_half_order,
    sequence_geometry_metrics,
    sparse_spikes_to_trial_counts,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Extract cue-on/cue-off peak-firing maps and cue-off directional-alignment metrics."
    )
    p.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2] / "results"))
    p.add_argument("--output-dir", default=None)
    p.add_argument("--training-seeds", default="auto")
    p.add_argument("--conditions", default=",".join(CONDITION_ORDER))
    p.add_argument("--prefixes", default="1,2,3,4")
    p.add_argument("--replay-seeds", default="paired")
    p.add_argument("--pool-size", type=int, default=5)
    p.add_argument("--bin-steps", type=int, default=20)
    p.add_argument("--phase-dur", type=int, default=20)
    p.add_argument("--n-segments", type=int, default=5)
    p.add_argument("--map-k", type=int, default=150)
    p.add_argument("--smooth-sigma-bins", type=float, default=1.0)
    p.add_argument("--min-peak-count", type=float, default=0.02)
    p.add_argument("--max-peak-diff-frac", type=float, default=0.20)
    p.add_argument(
        "--local-lag-frac",
        type=float,
        default=0.10,
        help=(
            "Rank interval used for local displacement alignment, expressed as "
            "a fraction of the selected sequence length (default: 0.10)."
        ),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not (0 < args.local_lag_frac < 1):
        raise ValueError("--local-lag-frac must lie between 0 and 1")

    root = Path(args.results_root)
    out = Path(args.output_dir) if args.output_dir else root / "partial_cue_completion"
    out.mkdir(parents=True, exist_ok=True)

    conditions = parse_str_list(args.conditions)
    prefixes = parse_int_list(args.prefixes)
    if args.training_seeds.strip().lower() == "auto":
        training_seeds = discover_training_seeds(root, conditions)
    else:
        training_seeds = parse_int_list(args.training_seeds)
    if not training_seeds:
        raise RuntimeError("No training seeds found")

    metric_rows: List[Dict] = []
    map_sum = None
    map_count = None
    coords = None
    pool_grid = None
    grid_size = None
    group_seed_counts = np.zeros((len(conditions), len(prefixes)), dtype=np.int32)

    for ci, condition in enumerate(conditions):
        for pi, prefix in enumerate(prefixes):
            for training_seed in training_seeds:
                counts_list = []
                config0 = None
                used_rp = []

                for rp in resolve_replay_seeds(args.replay_seeds, training_seed):
                    paths = replay_paths(root, training_seed, condition, prefix, rp)
                    if not paths["summary"].exists() or not paths["spikes"].exists():
                        continue
                    cfg = load_summary_config(paths["summary"])
                    this_grid = int(cfg.get("grid_size", 250))
                    stable_since = int(cfg.get("stable_since", 1500))
                    input_cycle = int(cfg["input_cycle"])
                    steps = int(cfg["steps"])
                    Xi = sparse_spikes_to_trial_counts(
                        paths["spikes"],
                        grid_size=this_grid,
                        pool_size=args.pool_size,
                        stable_since=stable_since,
                        input_cycle=input_cycle,
                        steps=steps,
                        bin_steps=args.bin_steps,
                    )
                    counts_list.append(Xi)
                    config0 = cfg
                    used_rp.append(rp)

                if not counts_list:
                    print(f"[MISS] Seed{training_seed} {condition} prefix{prefix}", flush=True)
                    continue

                X = np.concatenate(counts_list, axis=0)
                cfg = config0
                grid_size = int(cfg.get("grid_size", 250))
                input_cycle = int(cfg["input_cycle"])
                n_bins = X.shape[2]
                visible_mask, hidden_mask, mask_info = make_prefix_masks_1d(
                    n_bins=n_bins,
                    input_cycle=input_cycle,
                    phase_dur=args.phase_dur,
                    bin_steps=args.bin_steps,
                    prefix=prefix,
                    n_segments=args.n_segments,
                )

                if coords is None:
                    coords = pooled_unit_coordinates(grid_size, args.pool_size)
                    pool_grid = int(np.ceil(grid_size / args.pool_size))
                    n_units = len(coords)
                    map_sum = {
                        "cue_on": np.zeros(
                            (len(conditions), len(prefixes), n_units), dtype=np.float64
                        ),
                        "cue_off": np.zeros(
                            (len(conditions), len(prefixes), n_units), dtype=np.float64
                        ),
                    }
                    map_count = {
                        "cue_on": np.zeros(
                            (len(conditions), len(prefixes), n_units), dtype=np.int32
                        ),
                        "cue_off": np.zeros(
                            (len(conditions), len(prefixes), n_units), dtype=np.int32
                        ),
                    }

                cue_on_seq = select_split_half_order(
                    X,
                    visible_mask,
                    k=args.map_k,
                    min_peak_count=args.min_peak_count,
                    max_peak_diff_frac=args.max_peak_diff_frac,
                    smooth_sigma_bins=args.smooth_sigma_bins,
                )
                cue_off_seq = select_split_half_order(
                    X,
                    hidden_mask,
                    k=args.map_k,
                    min_peak_count=args.min_peak_count,
                    max_peak_diff_frac=args.max_peak_diff_frac,
                    smooth_sigma_bins=args.smooth_sigma_bins,
                )

                group_seed_counts[ci, pi] += 1
                for epoch_name, seq in (("cue_on", cue_on_seq), ("cue_off", cue_off_seq)):
                    order = np.asarray(seq.get("order", []), dtype=int)
                    rank = np.asarray(seq.get("rank", []), dtype=np.float32)
                    if len(order):
                        map_sum[epoch_name][ci, pi, order] += rank
                        map_count[epoch_name][ci, pi, order] += 1

                order = np.asarray(cue_off_seq.get("order", []), dtype=int)

                geometry = sequence_geometry_metrics(
                    order,
                    coords=coords,
                    local_lag_frac=args.local_lag_frac,
                )
                metric_rows.append(
                    {
                        "training_seed": training_seed,
                        "condition": condition,
                        "prefix": prefix,
                        "cue_fraction": prefix / float(args.n_segments),
                        "n_replay_runs": len(used_rp),
                        "n_trials": X.shape[0],
                        "visible_bins": mask_info["visible_bins"],
                        "hidden_bins": mask_info["hidden_bins"],
                        "split_half_tau": float(cue_off_seq.get("split_half_tau", np.nan)),
                        "n_active": int(cue_off_seq.get("n_active", 0)),
                        "n_reliable": int(cue_off_seq.get("n_reliable", 0)),
                        "cue_on_split_half_tau": float(cue_on_seq.get("split_half_tau", np.nan)),
                        "cue_on_n_active": int(cue_on_seq.get("n_active", 0)),
                        "cue_on_n_reliable": int(cue_on_seq.get("n_reliable", 0)),
                        **geometry,
                    }
                )
                print(
                    f"[DONE] Seed{training_seed} {condition} prefix{prefix}: "
                    f"K={len(order)}, A_EL={geometry['early_late_alignment']:.3f}, "
                    f"A_local={geometry['local_displacement_alignment']:.3f}",
                    flush=True,
                )

    if map_sum is None or not metric_rows or coords is None or grid_size is None:
        raise RuntimeError("No complete replay datasets were analyzed")

    with np.errstate(invalid="ignore", divide="ignore"):
        cue_on_mean_rank = map_sum["cue_on"] / np.where(
            map_count["cue_on"] > 0, map_count["cue_on"], np.nan
        )
        cue_off_mean_rank = map_sum["cue_off"] / np.where(
            map_count["cue_off"] > 0, map_count["cue_off"], np.nan
        )
    cue_on_selection_frequency = map_count["cue_on"] / np.maximum(group_seed_counts[:, :, None], 1)
    cue_off_selection_frequency = map_count["cue_off"] / np.maximum(group_seed_counts[:, :, None], 1)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out / "peak_order_metrics.csv", index=False)
    np.savez_compressed(
        out / "group_peak_order_maps.npz",
        mean_rank=cue_off_mean_rank.astype(np.float32),
        selection_frequency=cue_off_selection_frequency.astype(np.float32),
        cue_on_mean_rank=cue_on_mean_rank.astype(np.float32),
        cue_on_selection_frequency=cue_on_selection_frequency.astype(np.float32),
        cue_off_mean_rank=cue_off_mean_rank.astype(np.float32),
        cue_off_selection_frequency=cue_off_selection_frequency.astype(np.float32),
        coords=coords.astype(np.float32),
        conditions=np.array(conditions, dtype="U32"),
        prefixes=np.array(prefixes, dtype=np.int16),
        group_seed_counts=group_seed_counts,
        grid_size=np.array([grid_size], dtype=np.int16),
        pool_size=np.array([args.pool_size], dtype=np.int16),
        pool_grid=np.array([pool_grid], dtype=np.int16),
        local_lag_frac=np.array([args.local_lag_frac], dtype=np.float32),
    )
    print(f"[SAVED] {out / 'peak_order_metrics.csv'}")
    print(f"[SAVED] {out / 'group_peak_order_maps.npz'}")


if __name__ == "__main__":
    main()
