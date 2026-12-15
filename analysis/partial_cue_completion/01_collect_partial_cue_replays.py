#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

from completion_utils import CONDITION_ORDER, parse_int_list, parse_str_list, replay_paths, resolve_replay_seeds


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect prefix-cue / cue-off replays from saved circuit weights.")
    p.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2] / "results"))
    p.add_argument("--main-py", default=str(Path(__file__).resolve().parents[2] / "simulation" / "main.py"))
    p.add_argument("--training-seeds", default="0-49")
    p.add_argument("--conditions", default=",".join(CONDITION_ORDER))
    p.add_argument("--prefixes", default="1,2,3,4")
    p.add_argument("--replay-seeds", default="paired", help="paired, or a comma/range list reused for every trained circuit")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--gpu-ids", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,3,4,5,6,7"))
    p.add_argument(
        "--tasks-per-gpu",
        type=int,
        default=3,
        help="Maximum number of replay simulations run concurrently on each GPU (default: 3).",
    )
    p.add_argument("--phase-dur", type=int, default=20)
    p.add_argument("--amp", type=float, default=20.0)
    p.add_argument("--radius", type=float, default=6.0)
    p.add_argument("--bounds", default="0.1,0.9")
    p.add_argument("--speed", type=float, default=0.15)
    p.add_argument("--training-speed-label", default="", help="Tag encoded in replay filenames")
    p.add_argument("--cue-speed-label", default="", help="Tag encoded in replay filenames")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def cleanup_suffix(exp_dir: Path, suffix: str) -> None:
    for stem in ["Spikes", "summary", "V_trace", "Weights", "Weights_final", "Firing_rate"]:
        ext = ".pt" if stem == "summary" else ".bin"
        p = exp_dir / f"{stem}{suffix}{ext}"
        if p.exists():
            p.unlink()


def build_tasks(args: argparse.Namespace) -> List[Dict]:
    root = Path(args.results_root)
    main_py = Path(args.main_py).resolve()
    if not main_py.exists():
        raise FileNotFoundError(f"main.py not found: {main_py}")

    conditions = parse_str_list(args.conditions)
    prefixes = parse_int_list(args.prefixes)
    tasks: List[Dict] = []
    for training_seed in parse_int_list(args.training_seeds):
        seed_root = root / f"Seed{training_seed}"
        for condition in conditions:
            exp_dir = seed_root / condition
            final_weights = exp_dir / "Weights_final.bin"
            if condition != "Raw" and not final_weights.exists():
                print(f"[WAIT] missing {final_weights}", flush=True)
                continue
            for rp in resolve_replay_seeds(args.replay_seeds, training_seed):
                for prefix in prefixes:
                    paths = replay_paths(root, training_seed, condition, prefix, rp)
                    tag = ""
                    if args.training_speed_label or args.cue_speed_label:
                        if not (args.training_speed_label and args.cue_speed_label):
                            raise ValueError("both --training-speed-label and --cue-speed-label are required when tagging")
                        tag = f"_tr-{args.training_speed_label}_cue-{args.cue_speed_label}"
                    suffix = f"{tag}_prefix{prefix}_rp{rp}"
                    paths = {
                        **paths,
                        "suffix": Path(suffix),
                        "summary": exp_dir / f"summary{suffix}.pt",
                        "spikes": exp_dir / f"Spikes{suffix}.bin",
                    }
                    if paths["summary"].exists() and paths["spikes"].exists() and not args.overwrite:
                        continue
                    tasks.append({
                        "training_seed": training_seed,
                        "replay_seed": rp,
                        "condition": condition,
                        "prefix": prefix,
                        "seed_root": seed_root,
                        "exp_dir": exp_dir,
                        "final_weights": final_weights if condition != "Raw" else None,
                        "suffix": suffix,
                        "summary": paths["summary"],
                        "spikes": paths["spikes"],
                        "main_py": main_py,
                    })
    return tasks


def run_task(task: Dict, args: argparse.Namespace, gpu_queue: queue.Queue) -> Tuple[int, str, int, int]:
    gpu = gpu_queue.get()
    try:
        task["exp_dir"].mkdir(parents=True, exist_ok=True)
        log_dir = task["seed_root"] / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        if args.overwrite:
            cleanup_suffix(task["exp_dir"], task["suffix"])

        cmd = [
            sys.executable,
            str(task["main_py"]),
            "--root", str(task["seed_root"]),
            "--seed", str(task["replay_seed"]),
            "--name", task["condition"],
            "--use_stdp", "False",
            "--input", f"prefix{task['prefix']}",
            "--rounds", str(args.rounds),
            "--phase_dur", str(args.phase_dur),
            "--amp", str(args.amp),
            "--rad", str(args.radius),
            "--bounds", str(args.bounds),
            "--speed", str(args.speed),
            "--save_weights", "False",
            "--save_final_weights", "False",
            "--save_v_traces", "False",
            "--save_firing_rate", "-1",
            "--suffix", task["suffix"],
            "--validate_baseline_path", "True",
        ]
        if task["final_weights"] is not None:
            cmd.extend(["--init_weights", str(task["final_weights"])])

        label = (
            f"Seed{task['training_seed']} {task['condition']} "
            f"prefix{task['prefix']} rp{task['replay_seed']}"
        )
        if args.dry_run:
            print("[DRY]", " ".join(cmd), flush=True)
            return task["training_seed"], task["condition"], task["prefix"], task["replay_seed"]

        log_path = log_dir / (
            f"partial_cue_{task['condition']}_prefix{task['prefix']}_rp{task['replay_seed']}.out"
        )
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        print(f"[RUN] {label} on GPU {gpu}", flush=True)
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"{label} failed with code {proc.returncode}; see {log_path}")
        if not task["summary"].exists() or not task["spikes"].exists():
            raise RuntimeError(f"{label} finished without expected outputs")
        print(f"[DONE] {label}", flush=True)
        return task["training_seed"], task["condition"], task["prefix"], task["replay_seed"]
    finally:
        gpu_queue.put(gpu)


def main() -> None:
    args = parse_args()
    if args.tasks_per_gpu < 1:
        raise ValueError("--tasks-per-gpu must be >= 1")
    tasks = build_tasks(args)
    if not tasks:
        print("[INFO] All requested partial-cue replays already exist or weights are missing.")
        return
    gpus = [x.strip() for x in args.gpu_ids.split(",") if x.strip()]
    if not gpus:
        raise RuntimeError("No GPU IDs supplied")
    q: queue.Queue = queue.Queue()
    for gpu in gpus:
        for _ in range(max(1, args.tasks_per_gpu)):
            q.put(gpu)
    max_workers = min(len(tasks), len(gpus) * max(1, args.tasks_per_gpu))
    print(
        f"[INFO] {len(tasks)} tasks; {len(gpus)} GPUs; "
        f"{args.tasks_per_gpu} tasks/GPU; {max_workers} concurrent workers"
    )
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(run_task, task, args, q) for task in tasks]
        for fut in as_completed(futures):
            fut.result()
    print(f"[DONE] collection finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
