#!/usr/bin/env python3
"""Collect paired intact and post-offset E->E-silenced formal trials.

Every trained network uses its own independently calibrated stochastic-drive
parameters. Calibration and formal replay seeds must be disjoint. For each
formal replay, intact and silenced trials run sequentially on the same GPU with
the same simulation seed.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import os
import queue
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import pandas as pd

from control_analysis_utils import parse_ints
from control_runner import run_control_trial


def run_pair(task: Dict, args: argparse.Namespace, gpu_queue: queue.Queue) -> Dict:
    gpu = gpu_queue.get()
    try:
        suffix = f"_prefix{task['prefix']}_rp{task['replay']}"
        intact_root = Path(task["intact_dir"])
        silenced_root = Path(task["silenced_dir"])
        intact_log = Path(args.log_dir) / f"Seed{task['seed']}_intact_prefix{task['prefix']}_rp{task['replay']}.out"
        silenced_log = Path(args.log_dir) / f"Seed{task['seed']}_silenced_prefix{task['prefix']}_rp{task['replay']}.out"
        intact_status = run_control_trial(
            python=args.python, control_main=args.control_main, sim_dir=args.sim_dir, gpu=gpu,
            out_root=intact_root, log_path=intact_log, sim_seed=task["sim_seed"],
            prefix=task["prefix"], full_weights=Path(task["full"]), silenced_weights=None,
            mode="none", drive_mean_e=0.0, drive_mean_i=0.0,
            drive_log_sigma=task["drive_log_sigma"], suffix=suffix, overwrite=args.overwrite,
        )
        silenced_status = run_control_trial(
            python=args.python, control_main=args.control_main, sim_dir=args.sim_dir, gpu=gpu,
            out_root=silenced_root, log_path=silenced_log, sim_seed=task["sim_seed"],
            prefix=task["prefix"], full_weights=Path(task["full"]),
            silenced_weights=Path(task["silenced"]), mode="post_offset",
            drive_mean_e=task["drive_mean_e"], drive_mean_i=task["drive_mean_i"],
            drive_log_sigma=task["drive_log_sigma"], suffix=suffix, overwrite=args.overwrite,
        )
        return {
            **task,
            "intact_status": intact_status,
            "silenced_status": silenced_status,
            "gpu": gpu,
        }
    finally:
        gpu_queue.put(gpu)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--sim-dir", default=str(Path(__file__).resolve().parents[2] / "simulation"))
    parser.add_argument("--control-main", default=str(Path(__file__).with_name("main_post_offset_control.py")))
    parser.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2] / "results"))
    parser.add_argument("--rate-match-csv", default=str(Path(__file__).resolve().parents[2] / "results/post_offset_silencing_v3/rate_match_parameters_by_seed.csv"))
    parser.add_argument("--seeds", default="0-49")
    parser.add_argument("--formal-replays", default="10000-10004")
    parser.add_argument("--calibration-replays", default="10020-10023")
    parser.add_argument("--prefix", type=int, default=2)
    parser.add_argument("--source-condition", default="Trajectory_trained")
    parser.add_argument("--silenced-weight-condition", default="Trajectory_trained_EE_silenced")
    parser.add_argument("--intact-output-condition", default="Trajectory_trained_postoffset_intact_v3")
    parser.add_argument("--silenced-output-condition", default="Trajectory_trained_postoffset_silenced_v3")
    parser.add_argument("--seed-stride", type=int, default=100000)
    parser.add_argument("--gpu-ids", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5"))
    parser.add_argument("--tasks-per-gpu", type=int, default=1)
    parser.add_argument("--log-dir", default=str(Path(__file__).resolve().parents[2] / "results/post_offset_silencing_v3/logs/formal_collection"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    formal_replays = parse_ints(args.formal_replays)
    calibration_replays = set(parse_ints(args.calibration_replays))
    if calibration_replays.intersection(formal_replays):
        raise ValueError("Calibration and formal replay seeds must be disjoint")
    seeds = parse_ints(args.seeds)
    params = pd.read_csv(args.rate_match_csv)
    if "accepted" not in params.columns:
        raise KeyError("rate-match CSV lacks accepted column")
    if params["accepted"].dtype == object:
        params["accepted"] = params["accepted"].astype(str).str.lower().isin({"true", "1", "yes"})
    else:
        params["accepted"] = params["accepted"].astype(bool)
    params = params[(params["prefix"] == args.prefix) & params["training_seed"].isin(seeds)].copy()
    if set(params["training_seed"].astype(int)) != set(seeds):
        missing = sorted(set(seeds) - set(params["training_seed"].astype(int)))
        raise KeyError(f"missing per-seed calibration parameters: {missing}")
    if not bool(params["accepted"].all()):
        bad = params.loc[~params["accepted"], "training_seed"].astype(int).tolist()
        raise RuntimeError(f"unaccepted calibration seeds: {bad}")
    params = params.set_index("training_seed")

    root = Path(args.results_root)
    tasks: List[Dict] = []
    for seed in seeds:
        row = params.loc[seed]
        full = root / f"Seed{seed}" / args.source_condition / "Weights_final.bin"
        silenced = root / f"Seed{seed}" / args.silenced_weight_condition / "Weights_final.bin"
        if not full.exists() or not silenced.exists():
            raise FileNotFoundError(f"missing weights: {full} or {silenced}")
        for replay in formal_replays:
            tasks.append({
                "seed": seed,
                "prefix": args.prefix,
                "replay": replay,
                "sim_seed": replay + seed * args.seed_stride,
                "full": str(full),
                "silenced": str(silenced),
                "drive_mean_e": float(row["drive_mean_e"]),
                "drive_mean_i": float(row["drive_mean_i"]),
                "drive_log_sigma": float(row["drive_log_sigma"]),
                "intact_dir": str(root / f"Seed{seed}" / args.intact_output_condition),
                "silenced_dir": str(root / f"Seed{seed}" / args.silenced_output_condition),
            })

    gpus = [item.strip() for item in str(args.gpu_ids).split(",") if item.strip()]
    if not gpus:
        raise ValueError("no GPU IDs supplied")
    gpu_queue: queue.Queue = queue.Queue()
    for gpu in gpus:
        for _ in range(max(1, args.tasks_per_gpu)):
            gpu_queue.put(gpu)

    print(
        f"[INFO] {len(tasks)} paired formal jobs = {2 * len(tasks)} independent simulations; "
        f"{len(formal_replays)} replay trials per network",
        flush=True,
    )
    results: List[Dict] = []
    with ThreadPoolExecutor(max_workers=min(len(tasks), len(gpus) * max(1, args.tasks_per_gpu))) as executor:
        futures = [executor.submit(run_pair, task, args, gpu_queue) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            print(
                f"[{index}/{len(futures)}] Seed{result['seed']} rp{result['replay']} "
                f"intact={result['intact_status']} silenced={result['silenced_status']} GPU={result['gpu']}",
                flush=True,
            )
    manifest = Path(args.rate_match_csv).parent / "formal_collection_manifest.csv"
    pd.DataFrame(results).sort_values(["seed", "replay"]).to_csv(manifest, index=False)
    print(f"[DONE] {manifest}", flush=True)


if __name__ == "__main__":
    main()
