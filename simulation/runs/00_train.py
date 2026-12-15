from pathlib import Path
import argparse
import os
import queue
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


DEFAULT_RESULT_ROOT = str(Path(__file__).resolve().parents[2] / "results")
DEFAULT_GPU_IDS = "0,1,3,4,5,6,7"
DEFAULT_SEEDS = "0-49"
DEFAULT_EXP_NAME = "Trajectory_trained"
TRAIN_INPUT_TYPE = "tracks"
TRAIN_ROUNDS = 150
DEFAULT_TRAIN_AMP = 20.0
UNWANTED_OUTPUT_PATTERNS = (
    "V_trace*.bin",
    "Firing_rate*.bin",
    "Weights.bin",
    "Weights_*.bin",
)


def _cleanup_unwanted_outputs(exp_dir: str) -> None:
    path = Path(exp_dir)
    if not path.exists():
        return
    for pattern in UNWANTED_OUTPUT_PATTERNS:
        for item in path.glob(pattern):
            if item.name.startswith("Weights_final"):
                continue
            if item.is_file():
                item.unlink()

def _default_main_py() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "main.py"))


def _parse_gpu_ids(raw: str = None) -> List[str]:
    raw = raw or os.environ.get("CUDA_VISIBLE_DEVICES") or os.environ.get("SAMPLE_GPU_IDS", DEFAULT_GPU_IDS)
    ids = [x.strip() for x in raw.split(",") if x.strip()]
    return list(dict.fromkeys(ids))


def _parse_seeds(raw: str) -> List[int]:
    seeds = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = [int(x.strip()) for x in part.split("-", 1)]
            step = 1 if end >= start else -1
            seeds.extend(range(start, end + step, step))
        else:
            seeds.append(int(part))
    return list(dict.fromkeys(seeds))


def _log_name(base: str, exp_name: str) -> str:
    if exp_name == DEFAULT_EXP_NAME:
        return base
    safe_name = exp_name.replace(os.sep, "_")
    return f"{base}_{safe_name}"


def _run_single_train_task(task: Dict, gpu_queue: queue.Queue) -> int:
    gpu_id = gpu_queue.get()
    seed = task["seed"]
    seed_root = os.path.join(task["result_root"], f"Seed{seed}")
    exp_dir = os.path.join(seed_root, task["name"])
    log_dir = os.path.join(seed_root, "logs")
    log_file = os.path.join(log_dir, f"{_log_name('train', task['name'])}.out")

    try:
        if task["overwrite"] and os.path.isdir(exp_dir) and not task["dry_run"]:
            shutil.rmtree(exp_dir)

        summary_path = os.path.join(exp_dir, "summary.pt")
        if not task["overwrite"] and os.path.exists(summary_path):
            if not task["dry_run"]:
                _cleanup_unwanted_outputs(exp_dir)
            print(f"[SKIP] Seed {seed}: {summary_path} exists.", flush=True)
            return seed

        cmd = [
            sys.executable,
            task["main_py"],
            "--root",
            seed_root,
            "--seed",
            str(seed),
            "--input",
            task["input_type"],
            "--rounds",
            str(task["rounds"]),
            "--amp",
            str(task["amp"]),
            "--save_weights",
            "False",
            "--save_final_weights",
            "True",
            "--save_v_traces",
            "False",
            "--save_firing_rate",
            str(task["save_firing_rate"]),
            "--speed", str(task["speed"]),
            "--phase_dur", str(task["phase_dur"]),
            "--validate_baseline_path", str(task["validate_baseline_path"]),
        ]
        if task["input_type"] == "shuffled_tracks":
            cmd.extend(["--shuffle_seed", str(seed)])
        if task["name"] != DEFAULT_EXP_NAME:
            cmd.extend(["--name", task["name"]])

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        print(f"[RUN] Seed {seed} on GPU {gpu_id}: {' '.join(cmd)}", flush=True)
        if task["dry_run"]:
            print(f"[DRY] expected {summary_path} and {os.path.join(exp_dir, 'Weights_final.bin')}", flush=True)
            return seed
        os.makedirs(log_dir, exist_ok=True)
        with open(log_file, "w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Seed {seed} failed with exit code {proc.returncode}; see {log_file}")
        _cleanup_unwanted_outputs(exp_dir)
        return seed
    finally:
        gpu_queue.put(gpu_id)


def main():
    parser = argparse.ArgumentParser(description="Run tracks training for seeds 0..49.")
    parser.add_argument("--seeds", type=str, default=DEFAULT_SEEDS, help="Comma/range list, e.g. 0-49 or 0,1,2")
    parser.add_argument("--root", type=str, default=DEFAULT_RESULT_ROOT, help="Root directory containing Seed${SEED}")
    parser.add_argument("--main-py", type=str, default=_default_main_py(), help="Path to main.py")
    parser.add_argument("--name", type=str, default=DEFAULT_EXP_NAME, help="Experiment name; main.py default is Trajectory_trained")
    parser.add_argument("--amp", type=float, default=DEFAULT_TRAIN_AMP, help="Training stimulus amplitude")
    parser.add_argument("--input-type", choices=["tracks", "shuffled_tracks"], default=TRAIN_INPUT_TYPE)
    parser.add_argument("--speed", type=float, default=0.15)
    parser.add_argument("--phase-dur", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=TRAIN_ROUNDS)
    parser.add_argument("--gpu-ids", default=None, help="Comma-separated GPU IDs")
    parser.add_argument("--save-firing-rate", type=int, default=-1)
    parser.add_argument("--validate-baseline-path", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Delete and rerun existing seed result directories")
    args = parser.parse_args()

    gpu_ids = _parse_gpu_ids(args.gpu_ids)
    if not gpu_ids:
        raise RuntimeError("GPU pool is empty. Set CUDA_VISIBLE_DEVICES or SAMPLE_GPU_IDS.")
    if not os.path.exists(args.main_py):
        raise FileNotFoundError(f"main.py not found: {args.main_py}")

    tasks = [
        {
            "seed": seed,
            "result_root": args.root,
            "main_py": os.path.abspath(args.main_py),
            "name": args.name,
            "amp": args.amp,
            "input_type": args.input_type,
            "speed": args.speed,
            "phase_dur": args.phase_dur,
            "rounds": args.rounds,
            "save_firing_rate": args.save_firing_rate,
            "validate_baseline_path": args.validate_baseline_path,
            "dry_run": args.dry_run,
            "overwrite": args.overwrite,
        }
        for seed in _parse_seeds(args.seeds)
    ]
    if not tasks:
        print("[INFO] No seeds requested.", flush=True)
        return

    gpu_queue = queue.Queue()
    for gpu_id in gpu_ids:
        gpu_queue.put(gpu_id)

    workers = min(len(gpu_ids), len(tasks))
    print(f"[INFO] Training {len(tasks)} seeds with {len(gpu_ids)} GPUs, 1 task per GPU.", flush=True)
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_run_single_train_task, task, gpu_queue) for task in tasks]
        iterator = as_completed(futures)
        if tqdm is not None:
            iterator = tqdm(iterator, total=len(futures), desc="Training")
        for future in iterator:
            future.result()

    elapsed = time.time() - start_time
    print(f"[DONE] Training finished in {elapsed:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
