#!/usr/bin/env python3
"""Collect partial-cue replay data for Raw, Plasticity_only, and Trajectory_trained.

The analysis hierarchy is:
    training_seed -> one fixed recurrent weight matrix
    replay_label  -> one repeated-response realization for that fixed matrix
    rounds        -> repeated cycles averaged inside that realization

Raw connectivity is deterministic in the current simulator. To avoid producing the
same Raw realization 50 times, the simulator seed is derived from both
training_seed and replay_label. The same derived seed is used for all three
conditions within a training_seed, so initial membrane potentials and generated
noise are paired across conditions.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pipeline_utils import ensure_dir, load_summary_config, parse_int_list, parse_str_list, write_json


DEFAULT_CONDITIONS = ["Raw", "Plasticity_only", "Trajectory_trained"]


@dataclass(frozen=True)
class ReplayTask:
    training_seed: int
    condition: str
    prefix: int
    replay_label: int
    simulation_seed: int
    network_dir: str
    output_dir: str
    weight_path: Optional[str]
    suffix: str
    summary_path: str
    spikes_path: str
    stale_reason: str = ""


def find_weight_file(network_dir: Path) -> Path:
    candidates = [
        network_dir / "Weights_final.bin",
        network_dir / "FinalWeights.bin",
        network_dir / "weights_final.bin",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"No final recurrent-weight file found in {network_dir}. "
        "Expected Weights_final.bin."
    )


def replay_paths(output_dir: Path, prefix: int, replay_label: int) -> Dict[str, Path | str]:
    suffix = f"_prefix{int(prefix)}_rp{int(replay_label)}"
    return {
        "suffix": suffix,
        "summary": output_dir / f"summary{suffix}.pt",
        "spikes": output_dir / f"Spikes{suffix}.bin",
    }


def expected_simulation_seed(training_seed: int, replay_label: int, stride: int) -> int:
    seed = int(replay_label) + int(training_seed) * int(stride)
    if seed < 0 or seed > 2_147_483_647:
        raise ValueError(f"Derived simulation seed out of int32 range: {seed}")
    return seed


def completed_output_status(
    summary_path: Path,
    spikes_path: Path,
    *,
    expected_rounds: int,
    expected_seed: int,
    expected_prefix: int,
) -> Tuple[bool, str]:
    if not summary_path.exists() or not spikes_path.exists():
        return False, "missing output"
    if spikes_path.stat().st_size <= 0:
        return False, "empty spike file"
    try:
        cfg = load_summary_config(summary_path)
        got_seed = int(cfg.get("random_seed", cfg.get("Seed", -1)))
        if got_seed != int(expected_seed):
            return False, f"simulation seed {got_seed} != {expected_seed}"
        input_cycle = int(cfg["input_cycle"])
        stable_since = int(cfg.get("stable_since", 1500))
        steps = int(cfg["steps"])
        got_rounds = (steps - stable_since) // input_cycle
        if got_rounds != int(expected_rounds):
            return False, f"rounds {got_rounds} != {expected_rounds}"
        if "visible_prefix_segments" in cfg:
            got_prefix = int(cfg["visible_prefix_segments"])
            if got_prefix != int(expected_prefix):
                return False, f"prefix {got_prefix} != {expected_prefix}"
        input_type = str(cfg.get("input_type", "")).lower().replace("_", "")
        if input_type and input_type != f"prefix{int(expected_prefix)}":
            return False, f"input_type {input_type} != prefix{expected_prefix}"
    except Exception as exc:  # corrupted or incompatible summary
        return False, f"invalid summary: {type(exc).__name__}: {exc}"
    return True, "complete"


def cleanup_output(output_dir: Path, suffix: str) -> None:
    for stem, ext in [
        ("Spikes", ".bin"),
        ("summary", ".pt"),
        ("V_trace", ".bin"),
        ("Weights", ".bin"),
        ("Weights_final", ".bin"),
        ("Firing_rate", ".bin"),
    ]:
        path = output_dir / f"{stem}{suffix}{ext}"
        if path.exists():
            path.unlink()


def build_tasks(args: argparse.Namespace) -> Tuple[List[ReplayTask], List[Dict]]:
    results_root = Path(args.results_root)
    training_seeds = parse_int_list(args.training_seeds)
    replay_labels = parse_int_list(args.replay_seeds)
    prefixes = parse_int_list(args.prefixes)
    conditions = parse_str_list(args.conditions)

    if conditions != DEFAULT_CONDITIONS:
        unknown = [x for x in conditions if x not in DEFAULT_CONDITIONS]
        if unknown:
            raise ValueError(f"Unknown conditions: {unknown}; expected {DEFAULT_CONDITIONS}")
    if len(replay_labels) < 4:
        raise ValueError("At least four replay labels are required")
    if any(prefix not in (1, 2, 3, 4) for prefix in prefixes):
        raise ValueError(f"Prefixes must be 1,2,3,4; got {prefixes}")

    tasks: List[ReplayTask] = []
    groups: List[Dict] = []
    for training_seed in training_seeds:
        for condition in conditions:
            network_dir = results_root / f"Seed{training_seed}" / condition
            if condition == "Raw":
                ensure_dir(network_dir)
                weight_path: Optional[Path] = None
            else:
                if not network_dir.exists():
                    raise FileNotFoundError(f"Missing trained network directory: {network_dir}")
                weight_path = find_weight_file(network_dir)

            output_dir = ensure_dir(network_dir / args.replay_subdir)
            groups.append(
                {
                    "training_seed": training_seed,
                    "condition": condition,
                    "network_dir": str(network_dir),
                    "output_dir": str(output_dir),
                    "weight_path": None if weight_path is None else str(weight_path),
                }
            )

            for prefix in prefixes:
                for replay_label in replay_labels:
                    sim_seed = expected_simulation_seed(
                        training_seed,
                        replay_label,
                        args.simulation_seed_stride,
                    )
                    paths = replay_paths(output_dir, prefix, replay_label)
                    complete, reason = completed_output_status(
                        Path(paths["summary"]),
                        Path(paths["spikes"]),
                        expected_rounds=args.rounds,
                        expected_seed=sim_seed,
                        expected_prefix=prefix,
                    )
                    if complete and not args.overwrite:
                        continue
                    tasks.append(
                        ReplayTask(
                            training_seed=training_seed,
                            condition=condition,
                            prefix=prefix,
                            replay_label=replay_label,
                            simulation_seed=sim_seed,
                            network_dir=str(network_dir),
                            output_dir=str(output_dir),
                            weight_path=None if weight_path is None else str(weight_path),
                            suffix=str(paths["suffix"]),
                            summary_path=str(paths["summary"]),
                            spikes_path=str(paths["spikes"]),
                            stale_reason=reason,
                        )
                    )
    return tasks, groups


def validate_completed_task(task: ReplayTask, rounds: int) -> None:
    complete, reason = completed_output_status(
        Path(task.summary_path),
        Path(task.spikes_path),
        expected_rounds=rounds,
        expected_seed=task.simulation_seed,
        expected_prefix=task.prefix,
    )
    if not complete:
        raise RuntimeError(f"Output validation failed: {reason}")


def run_task(task: ReplayTask, args: argparse.Namespace, gpu_queue: queue.Queue) -> Dict:
    gpu_id = gpu_queue.get()
    try:
        output_dir = Path(task.output_dir)
        cleanup_output(output_dir, task.suffix)

        cmd = [
            args.python,
            args.main_py,
            "--root", task.network_dir,
            "--name", args.replay_subdir,
            "--seed", str(task.simulation_seed),
            "--use_stdp", "False",
            "--input", f"prefix{task.prefix}",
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
            "--suffix", task.suffix,
        ]
        if task.weight_path is not None:
            cmd.extend(["--init_weights", task.weight_path])

        label = (
            f"Seed{task.training_seed}_{task.condition}_"
            f"prefix{task.prefix}_rp{task.replay_label}"
        )
        if args.dry_run:
            print("[DRY]", " ".join(cmd), flush=True)
            return {**asdict(task), "status": "dry_run", "gpu": str(gpu_id)}

        log_dir = ensure_dir(args.log_dir)
        log_path = log_dir / f"{label}.out"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"{label} failed with exit code {proc.returncode}; see {log_path}")
        validate_completed_task(task, args.rounds)
        return {**asdict(task), "status": "done", "gpu": str(gpu_id), "log": str(log_path)}
    finally:
        gpu_queue.put(gpu_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect the final three-condition prefix dataset")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--main-py", required=True)
    parser.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2] / "results"))
    parser.add_argument("--replay-subdir", default="decoder_data")
    parser.add_argument("--training-seeds", default="0-49")
    parser.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS))
    parser.add_argument("--replay-seeds", default="10000-10019")
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--prefixes", default="1,2,3,4")
    parser.add_argument("--simulation-seed-stride", type=int, default=100000)
    parser.add_argument("--phase-dur", type=int, default=20)
    parser.add_argument("--amp", type=float, default=20.0)
    parser.add_argument("--radius", type=float, default=6.0)
    parser.add_argument("--bounds", default="0.1,0.9")
    parser.add_argument("--speed", type=float, default=0.15)
    parser.add_argument("--gpu-ids", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5"))
    parser.add_argument("--tasks-per-gpu", type=int, default=3)
    parser.add_argument("--log-dir", default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not Path(args.main_py).exists():
        raise FileNotFoundError(args.main_py)
    if args.tasks_per_gpu < 1:
        raise ValueError("--tasks-per-gpu must be >= 1")
    if not args.log_dir:
        args.log_dir = str(Path(args.results_root) / "biological_alignment" / "logs" / "collection")

    tasks, groups = build_tasks(args)
    manifest = {
        "results_root": args.results_root,
        "training_seeds": parse_int_list(args.training_seeds),
        "conditions": parse_str_list(args.conditions),
        "replay_labels": parse_int_list(args.replay_seeds),
        "prefixes": parse_int_list(args.prefixes),
        "rounds_per_replay": args.rounds,
        "simulation_seed_rule": (
            "simulation_seed = replay_label + training_seed * simulation_seed_stride; "
            "the same derived seed is used across all three conditions within a training seed"
        ),
        "simulation_seed_stride": args.simulation_seed_stride,
        "groups": groups,
        "pending_tasks": len(tasks),
        "total_requested_tasks": (
            len(parse_int_list(args.training_seeds))
            * len(parse_str_list(args.conditions))
            * len(parse_int_list(args.prefixes))
            * len(parse_int_list(args.replay_seeds))
        ),
    }
    write_json(Path(args.log_dir) / "collection_manifest.json", manifest)

    print(f"[FIXED CIRCUIT GROUPS] {len(groups)}", flush=True)
    print(f"[PENDING JOBS] {len(tasks)}", flush=True)
    if not tasks:
        print("[DONE] all requested outputs passed validation", flush=True)
        return

    gpu_ids = [x.strip() for x in str(args.gpu_ids).split(",") if x.strip()]
    if not gpu_ids:
        raise RuntimeError("No GPU IDs supplied")
    gpu_queue: queue.Queue = queue.Queue()
    for gpu in gpu_ids:
        for _ in range(args.tasks_per_gpu):
            gpu_queue.put(gpu)
    workers = min(len(tasks), len(gpu_ids) * args.tasks_per_gpu)
    print(f"[PARALLEL] workers={workers}; tasks/GPU={args.tasks_per_gpu}", flush=True)

    started = time.time()
    completed: List[Dict] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_task, task, args, gpu_queue) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            completed.append(result)
            print(
                f"[{index}/{len(futures)}] {result['status']} "
                f"Seed{result['training_seed']} {result['condition']} "
                f"prefix{result['prefix']} rp{result['replay_label']} "
                f"simseed={result['simulation_seed']}",
                flush=True,
            )
    write_json(Path(args.log_dir) / "collection_completed.json", {"tasks": completed})
    print(f"[DONE] elapsed={(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
