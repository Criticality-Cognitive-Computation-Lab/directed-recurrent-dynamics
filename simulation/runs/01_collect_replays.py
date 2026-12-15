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

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

DEFAULT_RESULT_ROOT = str(Path(__file__).resolve().parents[2] / "results")
DEFAULT_GPU_IDS = "0,1,3,4,5,6,7"
DEFAULT_SEEDS = "0-49"
DEFAULT_EXP_NAME = "Trajectory_trained"
TASKS_PER_GPU = 1
REPLAY_ROUNDS = 10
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


def _parse_gpu_ids() -> List[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES") or os.environ.get("SAMPLE_GPU_IDS", DEFAULT_GPU_IDS)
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


def _log_prefix(exp_name: str) -> str:
    if exp_name == DEFAULT_EXP_NAME:
        return "post_train"
    safe_name = exp_name.replace(os.sep, "_")
    return f"post_train_{safe_name}"


def _summary_config(summary_path: str) -> Dict:
    import torch

    try:
        summary = torch.load(summary_path, map_location="cpu", weights_only=False)
    except TypeError:
        summary = torch.load(summary_path, map_location="cpu")
    return summary.get("config", {})


def _run_single_replay_task(task: Dict, gpu_queue: queue.Queue) -> Tuple[int, str]:
    gpu_id = gpu_queue.get()
    seed = task["seed"]
    seed_root = os.path.join(task["result_root"], f"Seed{seed}")
    exp_dir = os.path.join(seed_root, task["name"])
    log_dir = os.path.join(seed_root, "logs")
    suffix = task["suffix"]
    log_file = os.path.join(log_dir, f"{_log_prefix(task['name'])}{suffix}.out")

    try:
        os.makedirs(log_dir, exist_ok=True)

        cmd = [
            sys.executable,
            task["main_py"],
            "--root",
            seed_root,
            "--seed",
            str(seed),
            "--use_stdp",
            "False",
            "--input",
            task["input_type"],
            "--rounds",
            str(task["rounds"]),
            "--init_weights",
            task["final_weights_path"],
            "--save_weights",
            "False",
            "--save_final_weights",
            "False",
            "--save_v_traces",
            "False",
            "--save_firing_rate",
            "-1",
            "--suffix",
            suffix,
        ]
        if task["steps"] is not None:
            cmd.extend(["--steps", str(task["steps"])])
        if task["name"] != DEFAULT_EXP_NAME:
            cmd.extend(["--name", task["name"]])

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        print(f"[RUN] Seed {seed} {task['variant']} on GPU {gpu_id}", flush=True)
        with open(log_file, "w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Seed {seed} {task['variant']} failed with exit code {proc.returncode}; see {log_file}")
        _cleanup_unwanted_outputs(exp_dir)
        return seed, task["variant"]
    finally:
        gpu_queue.put(gpu_id)


def main():
    parser = argparse.ArgumentParser(description="Run tracks/no-input post-training replays for seeds 0..49.")
    parser.add_argument("--seeds", type=str, default=DEFAULT_SEEDS, help="Comma/range list, e.g. 0-49 or 0,1,2")
    parser.add_argument("--root", type=str, default=DEFAULT_RESULT_ROOT, help="Root directory containing Seed${SEED}")
    parser.add_argument("--main-py", type=str, default=_default_main_py(), help="Path to main.py")
    parser.add_argument("--name", type=str, default=DEFAULT_EXP_NAME, help="Experiment name")
    parser.add_argument("--overwrite", action="store_true", help="Rerun replay summaries that already exist")
    args = parser.parse_args()

    gpu_ids = _parse_gpu_ids()
    if not gpu_ids:
        raise RuntimeError("GPU pool is empty. Set CUDA_VISIBLE_DEVICES or SAMPLE_GPU_IDS.")
    if not os.path.exists(args.main_py):
        raise FileNotFoundError(f"main.py not found: {args.main_py}")

    all_tasks = []
    for seed in _parse_seeds(args.seeds):
        seed_root = os.path.join(args.root, f"Seed{seed}")
        exp_dir = os.path.join(seed_root, args.name)
        _cleanup_unwanted_outputs(exp_dir)
        summary_path = os.path.join(exp_dir, "summary.pt")
        final_weights_path = os.path.join(exp_dir, "Weights_final.bin")
        if not os.path.exists(summary_path):
            print(f"[WAIT] Seed {seed}: missing {summary_path}", flush=True)
            continue
        if not os.path.exists(final_weights_path):
            print(f"[WAIT] Seed {seed}: missing {final_weights_path}", flush=True)
            continue

        config = _summary_config(summary_path)
        stable_since = int(config.get("stable_since", 1500))
        input_cycle = int(config.get("input_cycle", 1320))
        no_input_steps = stable_since + input_cycle * REPLAY_ROUNDS

        variants = [
            ("tracks", "tracks", None),
            ("none", "none", no_input_steps),
        ]
        for variant, input_type, steps in variants:
            suffix = f"_{variant}"
            replay_summary = os.path.join(exp_dir, f"summary{suffix}.pt")
            if not args.overwrite and os.path.exists(replay_summary):
                continue
            all_tasks.append(
                {
                    "seed": seed,
                    "result_root": args.root,
                    "main_py": os.path.abspath(args.main_py),
                    "name": args.name,
                    "final_weights_path": final_weights_path,
                    "variant": variant,
                    "input_type": input_type,
                    "rounds": REPLAY_ROUNDS,
                    "steps": steps,
                    "suffix": suffix,
                }
            )

    if not all_tasks:
        print("[INFO] All requested replay tasks are complete or waiting on training.", flush=True)
        return

    gpu_queue = queue.Queue()
    for gpu_id in gpu_ids:
        for _ in range(TASKS_PER_GPU):
            gpu_queue.put(gpu_id)

    max_workers = min(len(gpu_ids) * TASKS_PER_GPU, len(all_tasks))
    print(
        f"[INFO] Running {len(all_tasks)} replay tasks with {len(gpu_ids)} GPUs, "
        f"{TASKS_PER_GPU} tasks per GPU.",
        flush=True,
    )
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_run_single_replay_task, task, gpu_queue) for task in all_tasks]
        iterator = as_completed(futures)
        if tqdm is not None:
            iterator = tqdm(iterator, total=len(futures), desc="Post-train")
        for future in iterator:
            future.result()

    elapsed = time.time() - start_time
    print(f"[DONE] Post-training replays finished in {elapsed:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
