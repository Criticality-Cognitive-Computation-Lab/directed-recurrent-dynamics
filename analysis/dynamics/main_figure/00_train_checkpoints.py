#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import os
import queue
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from common import parse_int_spec, parse_str_spec

AMP_BY_CONDITION = {
    "Plasticity_only": 0.0,
    "Trajectory_trained": 20.0,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect training weight checkpoints every 10 rounds for illustrative seeds.")
    p.add_argument("--main-py", default=str(Path(__file__).resolve().parents[3] / "simulation" / "main.py"))
    p.add_argument("--output-root", default=str(Path(__file__).resolve().parents[3] / "results/dynamics/checkpoint_training"))
    p.add_argument("--seeds", default="999,1024")
    p.add_argument("--conditions", default="Plasticity_only,Trajectory_trained")
    p.add_argument("--rounds", type=int, default=150)
    p.add_argument("--checkpoint-interval", type=int, default=10)
    p.add_argument("--gpu-ids", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,3,4,5,6,7"))
    p.add_argument("--phase-dur", type=int, default=20)
    p.add_argument("--radius", type=float, default=6.0)
    p.add_argument("--bounds", default="0.1,0.9")
    p.add_argument("--speed", type=float, default=0.15)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def checkpoint_paths(exp_dir: Path, rounds: int, interval: int) -> List[Path]:
    return [exp_dir / "checkpoints" / f"Weights_round{r:03d}.bin" for r in range(interval, rounds + 1, interval)]


def split_checkpoints(exp_dir: Path, rounds: int, interval: int) -> None:
    combined = exp_dir / "Weights.bin"
    final = exp_dir / "Weights_final.bin"
    if not combined.is_file() or not final.is_file():
        raise FileNotFoundError(f"Missing {combined} or {final}")
    block_size = final.stat().st_size
    expected = rounds // interval
    total = combined.stat().st_size
    if block_size <= 0 or total != expected * block_size:
        raise RuntimeError(
            f"Unexpected checkpoint file size in {exp_dir}: Weights.bin={total}, "
            f"final block={block_size}, expected blocks={expected}."
        )
    out_dir = exp_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    with combined.open("rb") as handle:
        for index, round_id in enumerate(range(interval, rounds + 1, interval)):
            payload = handle.read(block_size)
            if len(payload) != block_size:
                raise RuntimeError(f"Short read at checkpoint {round_id} in {combined}")
            target = out_dir / f"Weights_round{round_id:03d}.bin"
            tmp = target.with_suffix(target.suffix + f".tmp.{os.getpid()}")
            tmp.write_bytes(payload)
            tmp.replace(target)
    manifest = out_dir / "manifest.tsv"
    manifest.write_text(
        "round\tpath\tbytes\n" + "\n".join(
            f"{r}\t{out_dir / f'Weights_round{r:03d}.bin'}\t{block_size}"
            for r in range(interval, rounds + 1, interval)
        ) + "\n",
        encoding="utf-8",
    )


def complete(exp_dir: Path, rounds: int, interval: int) -> bool:
    summary = exp_dir / "summary.pt"
    final = exp_dir / "Weights_final.bin"
    combined = exp_dir / "Weights.bin"
    checkpoints = checkpoint_paths(exp_dir, rounds, interval)
    return (
        summary.is_file()
        and final.is_file() and final.stat().st_size > 0
        and combined.is_file() and combined.stat().st_size > 0
        and all(p.is_file() and p.stat().st_size == final.stat().st_size for p in checkpoints)
    )


def worker(task: Dict, gpu_queue: queue.Queue, args: argparse.Namespace) -> Dict:
    gpu = gpu_queue.get()
    try:
        seed = task["seed"]
        condition = task["condition"]
        seed_root = Path(args.output_root) / f"Seed{seed}"
        exp_dir = seed_root / condition
        if complete(exp_dir, args.rounds, args.checkpoint_interval) and not args.overwrite:
            return {**task, "status": "skip", "gpu": gpu}
        if exp_dir.exists():
            shutil.rmtree(exp_dir)
        seed_root.mkdir(parents=True, exist_ok=True)
        log_dir = Path(args.output_root) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"Seed{seed}_{condition}_training.out"
        amp = AMP_BY_CONDITION[condition]
        cmd = [
            sys.executable, args.main_py,
            "--root", str(seed_root),
            "--name", condition,
            "--seed", str(seed),
            "--input", "tracks",
            "--rounds", str(args.rounds),
            "--amp", str(amp),
            "--phase_dur", str(args.phase_dur),
            "--rad", str(args.radius),
            "--bounds", args.bounds,
            "--speed", str(args.speed),
            "--use_stdp", "True",
            "--save_interval", str(args.checkpoint_interval),
            "--save_weights", "True",
            "--save_final_weights", "True",
            "--save_v_traces", "False",
            "--save_firing_rate", "-1",
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        print(f"[RUN] checkpoint training Seed{seed} {condition} GPU={gpu}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Training failed; see {log_path}")
        split_checkpoints(exp_dir, args.rounds, args.checkpoint_interval)
        if not complete(exp_dir, args.rounds, args.checkpoint_interval):
            raise RuntimeError(f"Checkpoint validation failed for {exp_dir}")
        return {**task, "status": "done", "gpu": gpu}
    finally:
        gpu_queue.put(gpu)


def main() -> None:
    args = parse_args()
    if args.rounds % args.checkpoint_interval != 0:
        raise ValueError("--rounds must be divisible by --checkpoint-interval")
    if args.checkpoint_interval != 10:
        raise ValueError(
            "The supplied NeuroFlow model writes Weights.bin every 10 input cycles. "
            "Use --checkpoint-interval 10 unless the simulator model is changed accordingly."
        )
    if not Path(args.main_py).is_file():
        raise FileNotFoundError(args.main_py)
    seeds = parse_int_spec(args.seeds)
    conditions = parse_str_spec(args.conditions)
    unknown = [c for c in conditions if c not in AMP_BY_CONDITION]
    if unknown:
        raise ValueError(f"Unsupported conditions: {unknown}")
    gpus = [x.strip() for x in args.gpu_ids.split(",") if x.strip()]
    if not gpus:
        raise ValueError("No GPUs supplied")
    tasks = [{"seed": s, "condition": c} for s in seeds for c in conditions]
    gpu_queue: queue.Queue = queue.Queue()
    for gpu in gpus:
        gpu_queue.put(gpu)
    with ThreadPoolExecutor(max_workers=min(len(tasks), len(gpus))) as ex:
        futures = [ex.submit(worker, task, gpu_queue, args) for task in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            print(f"[{i}/{len(tasks)}] Seed{result['seed']} {result['condition']} {result['status']}", flush=True)
    print(f"[DONE] checkpoint training: {args.output_root}")


if __name__ == "__main__":
    main()
