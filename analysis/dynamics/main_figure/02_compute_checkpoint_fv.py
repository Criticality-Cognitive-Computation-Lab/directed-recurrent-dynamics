#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import pandas as pd

from common import (
    checkpoint_replay_paths,
    compute_fv_pair,
    legacy_pca_replay_paths,
    parse_int_spec,
    parse_str_spec,
    paths_complete,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute FV trajectories from checkpoint replays.")
    p.add_argument("--replay-root", default=str(Path(__file__).resolve().parents[3] / "results/dynamics/checkpoint_replays"))
    p.add_argument(
        "--input-layout",
        choices=("checkpoint", "legacy-pca"),
        default="checkpoint",
        help="Use checkpoint_replays layout or the original CMSA baseline/inertia pca_data layout.",
    )
    p.add_argument("--legacy-run-name", default="15e-3_5e-3_20_30")
    p.add_argument(
        "--legacy-condition-map",
        default="Plasticity_only=baseline,Trajectory_trained=inertia",
        help="Output condition=source directory pairs for legacy-pca input.",
    )
    p.add_argument("--output-dir", default=str(Path(__file__).resolve().parents[3] / "results/dynamics"))
    p.add_argument("--seeds", default="999,1024")
    p.add_argument("--conditions", default="Plasticity_only,Trajectory_trained")
    p.add_argument("--rounds", default="10-150")
    p.add_argument("--round-step", type=int, default=10)
    p.add_argument("--sigma-ms", type=float, default=5.0)
    p.add_argument("--dt-ms", type=float, default=0.1)
    p.add_argument("--max-components", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ngpus", type=int, default=7)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def parse_condition_map(raw: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for item in str(raw).split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid condition mapping {item!r}; expected output=source")
        output_name, source_name = (part.strip() for part in item.split("=", 1))
        if not output_name or not source_name:
            raise ValueError(f"Invalid condition mapping {item!r}")
        mapping[output_name] = source_name
    return mapping


def worker(task: Dict, args: argparse.Namespace) -> Dict:
    result = compute_fv_pair(
        task["paths"],
        device_name=task["device_name"],
        sigma_ms=args.sigma_ms,
        dt_ms=args.dt_ms,
        max_components=args.max_components,
        svd_seed=task["seed"] + task["round_id"],
        analysis_seed=task["seed"] + 1000 * task["round_id"],
    )
    row = {"seed": task["seed"], "condition": task["condition"], "training_round": task["round_id"], **result}
    print(
        f"[DONE] Seed{task['seed']} {task['condition']} r{task['round_id']:04d}: FV={result['fv']:.4f}",
        flush=True,
    )
    return row


def main() -> None:
    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        pass
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "checkpoint_fv_metrics.csv"
    if out_csv.exists() and not args.overwrite:
        existing = pd.read_csv(out_csv)
    else:
        existing = pd.DataFrame()

    seeds = parse_int_spec(args.seeds)
    conditions = parse_str_spec(args.conditions)
    legacy_condition_map = parse_condition_map(args.legacy_condition_map)
    rounds = [r for r in parse_int_spec(args.rounds) if r % args.round_step == 0]
    done = set()
    if not existing.empty:
        done = set(zip(existing["seed"].astype(int), existing["condition"], existing["training_round"].astype(int)))

    tasks: List[Dict] = []
    for seed in seeds:
        for condition in conditions:
            for round_id in rounds:
                key = (seed, condition, round_id)
                if key in done and not args.overwrite:
                    continue
                if args.input_layout == "legacy-pca":
                    if condition not in legacy_condition_map:
                        raise KeyError(
                            f"No legacy source directory mapped for {condition!r}; "
                            f"available mappings: {legacy_condition_map}"
                        )
                    paths = legacy_pca_replay_paths(
                        args.replay_root,
                        seed,
                        legacy_condition_map[condition],
                        args.legacy_run_name,
                        round_id,
                    )
                else:
                    paths = checkpoint_replay_paths(args.replay_root, seed, condition, round_id)
                if not paths_complete(paths):
                    raise FileNotFoundError(f"Incomplete checkpoint replay pair: {paths}")
                tasks.append({"seed": seed, "condition": condition, "round_id": round_id, "paths": paths})

    if tasks:
        if args.device.startswith("cuda"):
            workers = min(max(1, args.ngpus), len(tasks))
            for i, task in enumerate(tasks):
                task["device_name"] = f"cuda:{i % max(1, args.ngpus)}"
        else:
            workers = min(max(1, args.workers), len(tasks))
            for task in tasks:
                task["device_name"] = "cpu"
        rows: List[Dict] = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(worker, task, args) for task in tasks]
            for future in as_completed(futures):
                rows.append(future.result())
        new = pd.DataFrame(rows)
        if not existing.empty and not args.overwrite:
            all_rows = pd.concat([existing, new], ignore_index=True)
        else:
            all_rows = new
    else:
        all_rows = existing
        print("[INFO] Checkpoint FV metrics already complete.", flush=True)

    all_rows = all_rows.drop_duplicates(["seed", "condition", "training_round"], keep="last")
    all_rows = all_rows.sort_values(["condition", "seed", "training_round"])
    all_rows.to_csv(out_csv, index=False)
    summary = (
        all_rows.groupby(["condition", "training_round"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            fv_mean=("fv", "mean"),
            fv_min=("fv", "min"),
            fv_max=("fv", "max"),
            fv_std=("fv", "std"),
        )
    )
    summary.to_csv(out_dir / "checkpoint_fv_summary.csv", index=False)
    print(f"[DONE] {out_csv}")


if __name__ == "__main__":
    main()
