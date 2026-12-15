#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import os
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from common import parse_int_spec, parse_str_spec, summary_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect evoked and spontaneous replays from every checkpoint weight file.")
    p.add_argument("--main-py", default=str(Path(__file__).resolve().parents[3] / "simulation" / "main.py"))
    p.add_argument("--checkpoint-root", default=str(Path(__file__).resolve().parents[3] / "results/dynamics/checkpoint_training"))
    p.add_argument("--output-root", default=str(Path(__file__).resolve().parents[3] / "results/dynamics/checkpoint_replays"))
    p.add_argument("--seeds", default="999,1024")
    p.add_argument("--conditions", default="Plasticity_only,Trajectory_trained")
    p.add_argument("--rounds", default="10-150")
    p.add_argument("--round-step", type=int, default=10)
    p.add_argument("--replay-rounds", type=int, default=10)
    p.add_argument("--gpu-ids", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,3,4,5,6,7"))
    p.add_argument("--tasks-per-gpu", type=int, default=1)
    p.add_argument("--phase-dur", type=int, default=20)
    p.add_argument("--amp", type=float, default=20.0)
    p.add_argument("--radius", type=float, default=6.0)
    p.add_argument("--bounds", default="0.1,0.9")
    p.add_argument("--speed", type=float, default=0.15)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def requested_rounds(raw: str, step: int) -> List[int]:
    values = parse_int_spec(raw)
    if len(values) == 2 and "-" in raw and values[1] == values[0] + 1:
        # Defensive only; parse_int_spec already expands ranges.
        values = list(range(values[0], values[-1] + 1, step))
    return [r for r in values if r % step == 0]


def output_paths(output_root: Path, seed: int, condition: str, round_id: int, variant: str):
    exp = output_root / f"Seed{seed}" / condition
    suffix = f"_r{round_id:04d}_{variant}"
    return exp, exp / f"summary{suffix}.pt", exp / f"Spikes{suffix}.bin", suffix


def output_complete(summary: Path, spikes: Path) -> bool:
    return summary.is_file() and spikes.is_file() and spikes.stat().st_size > 0


def run_task(task: Dict, gpu_queue: queue.Queue, args: argparse.Namespace) -> Dict:
    gpu = gpu_queue.get()
    try:
        seed = task["seed"]
        condition = task["condition"]
        round_id = task["round_id"]
        variant = task["variant"]
        exp_dir, summary, spikes, suffix = output_paths(Path(args.output_root), seed, condition, round_id, variant)
        if output_complete(summary, spikes) and not args.overwrite:
            return {**task, "status": "skip", "gpu": gpu}
        exp_dir.mkdir(parents=True, exist_ok=True)
        summary.unlink(missing_ok=True)
        spikes.unlink(missing_ok=True)

        training_dir = Path(args.checkpoint_root) / f"Seed{seed}" / condition
        checkpoint = training_dir / "checkpoints" / f"Weights_round{round_id:03d}.bin"
        training_summary = training_dir / "summary.pt"
        if not checkpoint.is_file() or not training_summary.is_file():
            raise FileNotFoundError(f"Missing checkpoint or summary: {checkpoint}, {training_summary}")
        cfg = summary_config(training_summary)
        stable = int(cfg.get("stable_since", 1500))
        cycle = int(cfg["input_cycle"])
        steps_none = stable + cycle * args.replay_rounds

        cmd = [
            sys.executable, args.main_py,
            "--root", str(Path(args.output_root) / f"Seed{seed}"),
            "--name", condition,
            "--seed", str(seed),
            "--use_stdp", "False",
            "--rounds", str(args.replay_rounds),
            "--init_weights", str(checkpoint),
            "--save_weights", "False",
            "--save_final_weights", "False",
            "--save_v_traces", "False",
            "--save_firing_rate", "-1",
            "--suffix", suffix,
        ]
        if variant == "tracks":
            cmd.extend([
                "--input", "tracks",
                "--amp", str(args.amp),
                "--phase_dur", str(args.phase_dur),
                "--rad", str(args.radius),
                "--bounds", args.bounds,
                "--speed", str(args.speed),
            ])
        elif variant == "none":
            cmd.extend(["--input", "none", "--steps", str(steps_none)])
        else:
            raise ValueError(variant)

        log_dir = Path(args.output_root) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"Seed{seed}_{condition}_r{round_id:04d}_{variant}.out"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        print(f"[RUN] Seed{seed} {condition} r{round_id:04d} {variant} GPU={gpu}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Replay failed; see {log_path}")
        if not output_complete(summary, spikes):
            raise RuntimeError(f"Incomplete replay output: {summary}, {spikes}")
        return {**task, "status": "done", "gpu": gpu}
    finally:
        gpu_queue.put(gpu)


def main() -> None:
    args = parse_args()
    if not Path(args.main_py).is_file():
        raise FileNotFoundError(args.main_py)
    seeds = parse_int_spec(args.seeds)
    conditions = parse_str_spec(args.conditions)
    rounds = [r for r in parse_int_spec(args.rounds) if r % args.round_step == 0]
    if not rounds:
        raise ValueError("No valid checkpoint rounds")
    tasks = [
        {"seed": seed, "condition": condition, "round_id": round_id, "variant": variant}
        for seed in seeds
        for condition in conditions
        for round_id in rounds
        for variant in ("tracks", "none")
    ]
    gpus = [x.strip() for x in args.gpu_ids.split(",") if x.strip()]
    if not gpus:
        raise ValueError("No GPUs supplied")
    gpu_queue: queue.Queue = queue.Queue()
    for gpu in gpus:
        for _ in range(max(1, args.tasks_per_gpu)):
            gpu_queue.put(gpu)
    workers = min(len(tasks), len(gpus) * max(1, args.tasks_per_gpu))
    print(f"[INFO] {len(tasks)} checkpoint replay tasks, workers={workers}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(run_task, task, gpu_queue, args) for task in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            print(
                f"[{i}/{len(tasks)}] Seed{result['seed']} {result['condition']} "
                f"r{result['round_id']:04d} {result['variant']} {result['status']}",
                flush=True,
            )
    print(f"[DONE] checkpoint replays: {args.output_root}")


if __name__ == "__main__":
    main()
