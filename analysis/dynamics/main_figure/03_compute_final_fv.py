#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import pandas as pd

from common import CONDITION_ORDER, compute_fv_pair, final_replay_paths, parse_int_spec, parse_str_spec, paths_complete


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect or compute final FV values for all matched network seeds.")
    p.add_argument("--results-root", default=str(Path(__file__).resolve().parents[3] / "results"))
    p.add_argument("--output-dir", default=str(Path(__file__).resolve().parents[3] / "results/dynamics"))
    p.add_argument("--seeds", default="0-49")
    p.add_argument("--conditions", default=",".join(CONDITION_ORDER))
    p.add_argument("--existing-metrics", default=None)
    p.add_argument("--sigma-ms", type=float, default=5.0)
    p.add_argument("--dt-ms", type=float, default=0.1)
    p.add_argument("--max-components", type=int, default=10)
    p.add_argument("--n-neuron-shuffles", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ngpus", type=int, default=7)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--force-recompute", action="store_true")
    return p.parse_args()


def normalize_existing(path: Path, seeds: List[int], conditions: List[str]) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if "exp_name" not in df.columns:
        if "condition" in df.columns:
            df = df.rename(columns={"condition": "exp_name"})
        else:
            return None
    if "fv" not in df.columns:
        if "fv_mean" in df.columns:
            df = df.rename(columns={"fv_mean": "fv"})
        else:
            return None
    df = df[df["seed"].isin(seeds) & df["exp_name"].isin(conditions)].copy()
    expected = {(s, c) for s in seeds for c in conditions}
    actual = set(zip(df["seed"].astype(int), df["exp_name"]))
    if not expected.issubset(actual):
        return None
    return df.drop_duplicates(["seed", "exp_name"], keep="last").sort_values(["seed", "exp_name"])


def worker(task: Dict, args: argparse.Namespace) -> Dict:
    result = compute_fv_pair(
        task["paths"],
        device_name=task["device_name"],
        sigma_ms=args.sigma_ms,
        dt_ms=args.dt_ms,
        max_components=args.max_components,
        svd_seed=task["seed"],
        n_neuron_shuffles=args.n_neuron_shuffles,
        analysis_seed=task["seed"] + 10000 * task["condition_index"],
    )
    print(f"[DONE] Seed{task['seed']} {task['condition']}: FV={result['fv']:.4f}", flush=True)
    return {"seed": task["seed"], "exp_name": task["condition"], **result}


def main() -> None:
    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        pass
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "final_fv_metrics.csv"
    seeds = parse_int_spec(args.seeds)
    conditions = parse_str_spec(args.conditions)

    if args.existing_metrics:
        existing_path = Path(args.existing_metrics)
    else:
        candidates = [
            out_dir / "pca_metrics.csv",
            Path(args.results_root) / "pca" / "sample_pca_metrics.csv",
        ]
        existing_path = next((path for path in candidates if path.is_file()), candidates[0])
    if not args.force_recompute:
        reused = normalize_existing(existing_path, seeds, conditions)
        if reused is not None:
            reused.to_csv(out_csv, index=False)
            print(f"[REUSE] Copied complete metrics from {existing_path} -> {out_csv}")
            return

    tasks: List[Dict] = []
    for seed in seeds:
        for ci, condition in enumerate(conditions):
            paths = final_replay_paths(args.results_root, seed, condition)
            if not paths_complete(paths):
                raise FileNotFoundError(f"Incomplete final replay pair: Seed{seed} {condition}: {paths}")
            tasks.append({"seed": seed, "condition": condition, "condition_index": ci, "paths": paths})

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
    df = pd.DataFrame(rows).sort_values(["seed", "exp_name"])
    df.to_csv(out_csv, index=False)
    print(f"[DONE] {out_csv}")


if __name__ == "__main__":
    main()
