#!/usr/bin/env python3
"""Robust per-network calibration of stochastic post-offset drive.

Changes from v3.0:
* finite-difference Jacobians are estimated from the mean across every
  calibration replay, not from one arbitrarily chosen replay;
* failed seeds resume from their previously best drive means;
* a damped line search and coordinate fallback prevent one noisy Jacobian
  estimate from terminating calibration;
* subset rescue runs merge into the existing master parameter table instead
  of replacing accepted rows from other seeds.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import os
import queue
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from control_analysis_utils import epoch_rates, parse_ints
from control_runner import output_paths, run_control_trial, tag_float

CONTROL_VERSION = "per_seed_stochastic_drive_v3_1"
COMPATIBLE_PRIOR_VERSIONS = {"per_seed_stochastic_drive_v3", CONTROL_VERSION}


def atomic_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def candidate_root(base: Path, mean_e: float, mean_i: float, replay: int) -> Path:
    return base / "candidates" / f"e{tag_float(mean_e)}_i{tag_float(mean_i)}" / f"rp{replay}"


def rate_pair(summary: Path, spikes: Path) -> np.ndarray:
    rates = epoch_rates(summary, spikes)
    return np.asarray([rates["cue_off_e_rate"], rates["cue_off_i_rate"]], dtype=float)


def accepted(errors: np.ndarray, tolerance: float) -> bool:
    return bool(np.all(np.isfinite(errors)) and np.all(np.abs(errors) <= tolerance))


def solve_update(
    base_mean: np.ndarray,
    base_rate: np.ndarray,
    target_rate: np.ndarray,
    probe_e_rate: np.ndarray,
    probe_i_rate: np.ndarray,
    step_e: float,
    step_i: float,
    lower: np.ndarray,
    upper: np.ndarray,
    damping: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    if abs(step_e) <= 1e-9 or abs(step_i) <= 1e-9:
        return base_mean.copy(), {"jacobian_condition": float("inf")}
    jacobian = np.column_stack([
        (probe_e_rate - base_rate) / step_e,
        (probe_i_rate - base_rate) / step_i,
    ])
    condition = float(np.linalg.cond(jacobian)) if np.all(np.isfinite(jacobian)) else float("inf")
    residual = target_rate - base_rate
    try:
        delta = np.linalg.pinv(jacobian, rcond=1e-3) @ residual
    except np.linalg.LinAlgError:
        delta = np.zeros(2, dtype=float)

    if not np.all(np.isfinite(delta)) or condition > 1e4:
        # Population-wise proportional fallback. Cross-coupling is handled by
        # the subsequent full-replay validation and coordinate search.
        relative = residual / np.maximum(target_rate, 1e-6)
        delta = np.asarray([
            max(abs(base_mean[0]), 2.0) * relative[0],
            max(abs(base_mean[1]), 0.5) * relative[1],
        ])

    max_delta = np.asarray([max(4.0, 2.0 * abs(step_e)), max(2.0, 2.0 * abs(step_i))])
    delta = np.clip(delta, -max_delta, max_delta)
    proposal = np.clip(base_mean + damping * delta, lower, upper)
    return proposal, {
        "jacobian_ee": float(jacobian[0, 0]),
        "jacobian_ei": float(jacobian[0, 1]),
        "jacobian_ie": float(jacobian[1, 0]),
        "jacobian_ii": float(jacobian[1, 1]),
        "jacobian_condition": condition,
    }


def load_prior(path: Path) -> Dict | None:
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def calibrate_seed(seed: int, args: argparse.Namespace, gpu_queue: queue.Queue) -> Dict:
    gpu = gpu_queue.get()
    try:
        root = Path(args.results_root)
        full = root / f"Seed{seed}" / args.source_condition / "Weights_final.bin"
        silenced = root / f"Seed{seed}" / args.silenced_weight_condition / "Weights_final.bin"
        if not full.exists() or not silenced.exists():
            raise FileNotFoundError(f"missing weights: {full} or {silenced}")

        replays = parse_ints(args.calibration_replays)
        if len(replays) < 2:
            raise ValueError("Use at least two calibration replay seeds")
        prefix = int(args.prefix)
        seed_root = Path(args.calibration_root) / f"Seed{seed}" / f"prefix{prefix}"
        selected_json = seed_root / "selected.json"
        prior = load_prior(selected_json)
        if prior and not args.overwrite:
            exact_settings = (
                prior.get("control_version") == CONTROL_VERSION
                and prior.get("calibration_replays") == replays
                and np.isclose(float(prior.get("drive_log_sigma", -1)), args.drive_log_sigma)
                and np.isclose(float(prior.get("tolerance", -1)), args.tolerance)
            )
            if exact_settings and bool(prior.get("accepted", False)):
                print(f"[SKIP] Seed{seed} accepted calibration exists", flush=True)
                return prior

        history: List[Dict] = []
        trial_rows: List[Dict] = []
        intact_by_replay: Dict[int, np.ndarray] = {}
        for replay in replays:
            sim_seed = replay + seed * args.seed_stride
            out_root = seed_root / "intact" / f"rp{replay}"
            log = Path(args.log_dir) / f"Seed{seed}_intact_rp{replay}.out"
            status = run_control_trial(
                python=args.python, control_main=args.control_main, sim_dir=args.sim_dir, gpu=gpu,
                out_root=out_root, log_path=log, sim_seed=sim_seed, prefix=prefix,
                full_weights=full, silenced_weights=None, mode="none",
                drive_mean_e=0.0, drive_mean_i=0.0, drive_log_sigma=args.drive_log_sigma,
                overwrite=args.overwrite,
            )
            summary, spikes = output_paths(out_root)
            rates = rate_pair(summary, spikes)
            intact_by_replay[replay] = rates
            trial_rows.append({
                "training_seed": seed, "prefix": prefix, "replay_seed": replay,
                "kind": "intact", "drive_mean_e": 0.0, "drive_mean_i": 0.0,
                "e_rate": rates[0], "i_rate": rates[1], "status": status,
            })

        target = np.mean(np.stack([intact_by_replay[r] for r in replays]), axis=0)
        lower = np.asarray([args.min_mean_e, args.min_mean_i], dtype=float)
        upper = np.asarray([args.max_mean_e, args.max_mean_i], dtype=float)
        if prior and prior.get("control_version") in COMPATIBLE_PRIOR_VERSIONS:
            start = np.asarray([
                float(prior.get("drive_mean_e", args.initial_mean_e)),
                float(prior.get("drive_mean_i", args.initial_mean_i)),
            ])
            start_source = "prior_best"
        else:
            start = np.asarray([args.initial_mean_e, args.initial_mean_i], dtype=float)
            start_source = "default"
        current = np.clip(start, lower, upper)
        step_e = float(args.probe_step_e)
        step_i = float(args.probe_step_i)

        cache: Dict[Tuple[float, float, int], np.ndarray] = {}

        def run_candidate(mean: np.ndarray, replay: int) -> np.ndarray:
            key = (round(float(mean[0]), 8), round(float(mean[1]), 8), int(replay))
            if key in cache:
                return cache[key]
            sim_seed = replay + seed * args.seed_stride
            out_root = candidate_root(seed_root, float(mean[0]), float(mean[1]), replay)
            log = Path(args.log_dir) / (
                f"Seed{seed}_candidate_e{tag_float(mean[0])}_i{tag_float(mean[1])}_rp{replay}.out"
            )
            status = run_control_trial(
                python=args.python, control_main=args.control_main, sim_dir=args.sim_dir, gpu=gpu,
                out_root=out_root, log_path=log, sim_seed=sim_seed, prefix=prefix,
                full_weights=full, silenced_weights=silenced, mode="post_offset",
                drive_mean_e=float(mean[0]), drive_mean_i=float(mean[1]),
                drive_log_sigma=args.drive_log_sigma, overwrite=args.overwrite,
            )
            summary, spikes = output_paths(out_root)
            rates = rate_pair(summary, spikes)
            cache[key] = rates
            trial_rows.append({
                "training_seed": seed, "prefix": prefix, "replay_seed": replay,
                "kind": "silenced_candidate", "drive_mean_e": float(mean[0]),
                "drive_mean_i": float(mean[1]), "e_rate": rates[0], "i_rate": rates[1],
                "status": status,
            })
            return rates

        def validate_mean(mean: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
            rates = np.stack([run_candidate(mean, replay) for replay in replays])
            mean_rate = rates.mean(axis=0)
            errors = (mean_rate - target) / np.maximum(target, 1e-9)
            objective = float(np.linalg.norm(errors))
            return mean_rate, errors, objective

        def record(iteration: int, stage: str, mean: np.ndarray, mean_rate: np.ndarray,
                   errors: np.ndarray, objective: float, extra: Dict | None = None) -> None:
            row = {
                "training_seed": seed, "iteration": iteration, "stage": stage,
                "drive_mean_e": mean[0], "drive_mean_i": mean[1],
                "matched_e_rate": mean_rate[0], "matched_i_rate": mean_rate[1],
                "target_e_rate": target[0], "target_i_rate": target[1],
                "e_relative_error": errors[0], "i_relative_error": errors[1],
                "objective": objective,
            }
            if extra:
                row.update(extra)
            history.append(row)

        mean_rate, errors, objective = validate_mean(current)
        best = (objective, current.copy(), mean_rate.copy(), errors.copy(), 0)
        record(0, f"initial_validation_{start_source}", current, mean_rate, errors, objective)

        iteration = 0
        while not accepted(best[3], args.tolerance) and iteration < args.max_iterations:
            iteration += 1
            current = best[1].copy()
            base_rate, base_errors, base_objective = validate_mean(current)

            # All finite differences are averaged over the same replay set as the
            # target and acceptance criterion. This is the key v3.1 correction.
            e_probe_mean = current.copy()
            e_probe_mean[0] = min(current[0] + step_e, upper[0])
            if np.isclose(e_probe_mean[0], current[0]):
                e_probe_mean[0] = max(current[0] - step_e, lower[0])
            i_probe_mean = current.copy()
            i_probe_mean[1] = min(current[1] + step_i, upper[1])
            if np.isclose(i_probe_mean[1], current[1]):
                i_probe_mean[1] = max(current[1] - step_i, lower[1])
            effective_step_e = float(e_probe_mean[0] - current[0])
            effective_step_i = float(i_probe_mean[1] - current[1])
            e_probe_rate, _, _ = validate_mean(e_probe_mean)
            i_probe_rate, _, _ = validate_mean(i_probe_mean)

            proposal, jac = solve_update(
                current, base_rate, target, e_probe_rate, i_probe_rate,
                effective_step_e, effective_step_i, lower, upper, args.damping,
            )

            candidates: List[Tuple[str, np.ndarray]] = []
            for scale in (1.0, 0.5, 0.25):
                cand = np.clip(current + scale * (proposal - current), lower, upper)
                candidates.append((f"jacobian_line_{scale:g}", cand))

            # Coordinate and proportional fallbacks make progress when the local
            # Jacobian is noisy, ill-conditioned, or strongly nonlinear.
            for label, delta in (
                ("coord_e_plus", np.asarray([step_e, 0.0])),
                ("coord_e_minus", np.asarray([-step_e, 0.0])),
                ("coord_i_plus", np.asarray([0.0, step_i])),
                ("coord_i_minus", np.asarray([0.0, -step_i])),
            ):
                candidates.append((label, np.clip(current + delta, lower, upper)))
            proportional = np.clip(
                current + np.asarray([
                    max(current[0], 2.0) * (-base_errors[0]),
                    max(current[1], 0.5) * (-base_errors[1]),
                ]),
                lower,
                upper,
            )
            candidates.append(("proportional", proportional))

            seen = set()
            improved = False
            for stage, cand in candidates:
                key = (round(float(cand[0]), 8), round(float(cand[1]), 8))
                if key in seen or np.allclose(cand, current, atol=1e-6):
                    continue
                seen.add(key)
                cand_rate, cand_errors, cand_objective = validate_mean(cand)
                record(iteration, stage, cand, cand_rate, cand_errors, cand_objective, jac)
                if cand_objective < best[0]:
                    best = (cand_objective, cand.copy(), cand_rate.copy(), cand_errors.copy(), iteration)
                    improved = True
                if accepted(cand_errors, args.tolerance):
                    best = (cand_objective, cand.copy(), cand_rate.copy(), cand_errors.copy(), iteration)
                    break
            if accepted(best[3], args.tolerance):
                break
            if not improved:
                step_e = max(args.min_probe_step_e, step_e * 0.5)
                step_i = max(args.min_probe_step_i, step_i * 0.5)
            else:
                step_e = max(args.min_probe_step_e, step_e * args.probe_step_decay)
                step_i = max(args.min_probe_step_i, step_i * args.probe_step_decay)

        objective, current, mean_rate, errors, best_iteration = best
        is_accepted = accepted(errors, args.tolerance)
        result = {
            "control_version": CONTROL_VERSION,
            "training_seed": int(seed),
            "prefix": prefix,
            "calibration_replays": replays,
            "drive_mean_e": float(current[0]),
            "drive_mean_i": float(current[1]),
            "drive_log_sigma": float(args.drive_log_sigma),
            "target_e_rate": float(target[0]),
            "target_i_rate": float(target[1]),
            "matched_e_rate": float(mean_rate[0]),
            "matched_i_rate": float(mean_rate[1]),
            "e_relative_error": float(errors[0]),
            "i_relative_error": float(errors[1]),
            "objective": float(objective),
            "accepted": bool(is_accepted),
            "tolerance": float(args.tolerance),
            "best_iteration": int(best_iteration),
            "gpu": str(gpu),
        }
        pd.DataFrame(history).to_csv(seed_root / "calibration_history.csv", index=False)
        pd.DataFrame(trial_rows).to_csv(seed_root / "calibration_trial_rates.csv", index=False)
        atomic_json(selected_json, result)
        print(
            f"[CAL] Seed{seed} E={current[0]:.4g} I={current[1]:.4g} "
            f"err=({errors[0]:+.3f},{errors[1]:+.3f}) accepted={is_accepted}",
            flush=True,
        )
        return result
    finally:
        gpu_queue.put(gpu)


def collect_master(calibration_root: Path, prefix: int) -> pd.DataFrame:
    rows: List[Dict] = []
    for path in sorted(calibration_root.glob(f"Seed*/prefix{prefix}/selected.json")):
        obj = load_prior(path)
        if not obj or "training_seed" not in obj:
            continue
        rows.append(obj)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["training_seed", "prefix"]).drop_duplicates(
        ["training_seed", "prefix"], keep="last"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--sim-dir", default=str(Path(__file__).resolve().parents[2] / "simulation"))
    parser.add_argument("--control-main", default=str(Path(__file__).with_name("main_post_offset_control.py")))
    parser.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2] / "results"))
    parser.add_argument("--calibration-root", default=str(Path(__file__).resolve().parents[2] / "results/post_offset_silencing_v3/calibration"))
    parser.add_argument("--log-dir", default=str(Path(__file__).resolve().parents[2] / "results/post_offset_silencing_v3/logs/calibration"))
    parser.add_argument("--seeds", default="0-49")
    parser.add_argument("--prefix", type=int, default=2)
    parser.add_argument("--calibration-replays", default="10020-10023")
    parser.add_argument("--source-condition", default="Trajectory_trained")
    parser.add_argument("--silenced-weight-condition", default="Trajectory_trained_EE_silenced")
    parser.add_argument("--seed-stride", type=int, default=100000)
    parser.add_argument("--initial-mean-e", type=float, default=10.5)
    parser.add_argument("--initial-mean-i", type=float, default=1.0)
    parser.add_argument("--drive-log-sigma", type=float, default=0.5)
    parser.add_argument("--probe-step-e", type=float, default=2.0)
    parser.add_argument("--probe-step-i", type=float, default=0.5)
    parser.add_argument("--min-probe-step-e", type=float, default=0.25)
    parser.add_argument("--min-probe-step-i", type=float, default=0.05)
    parser.add_argument("--probe-step-decay", type=float, default=0.65)
    parser.add_argument("--damping", type=float, default=0.75)
    parser.add_argument("--min-mean-e", type=float, default=0.0)
    parser.add_argument("--max-mean-e", type=float, default=40.0)
    parser.add_argument("--min-mean-i", type=float, default=0.0)
    parser.add_argument("--max-mean-i", type=float, default=15.0)
    parser.add_argument("--tolerance", type=float, default=0.10)
    parser.add_argument("--max-iterations", type=int, default=6)
    parser.add_argument("--gpu-ids", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    seeds = parse_ints(args.seeds)
    gpus = [item.strip() for item in str(args.gpu_ids).split(",") if item.strip()]
    if not seeds or not gpus:
        raise ValueError("seeds and GPU IDs are required")
    gpu_queue: queue.Queue = queue.Queue()
    for gpu in gpus:
        gpu_queue.put(gpu)

    current_results: List[Dict] = []
    with ThreadPoolExecutor(max_workers=min(len(seeds), len(gpus))) as executor:
        futures = [executor.submit(calibrate_seed, seed, args, gpu_queue) for seed in seeds]
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            current_results.append(result)
            print(f"[{index}/{len(futures)}] Seed{result['training_seed']} accepted={result['accepted']}", flush=True)

    out = Path(args.calibration_root).parent
    out.mkdir(parents=True, exist_ok=True)
    master = collect_master(Path(args.calibration_root), args.prefix)
    if master.empty:
        raise RuntimeError("No selected calibration files found")
    master.to_csv(out / "rate_match_parameters_by_seed.csv", index=False)

    current = pd.DataFrame(current_results).sort_values("training_seed")
    print(current[[
        "training_seed", "drive_mean_e", "drive_mean_i", "e_relative_error",
        "i_relative_error", "objective", "accepted"
    ]].to_string(index=False), flush=True)

    failed_requested = current.loc[~current["accepted"].astype(bool)]
    all_failed = master.loc[~master["accepted"].astype(bool)]
    if len(all_failed):
        all_failed.to_csv(out / "UNMATCHED_SEEDS.csv", index=False)
    else:
        (out / "UNMATCHED_SEEDS.csv").unlink(missing_ok=True)
    if len(failed_requested):
        raise RuntimeError(
            f"{len(failed_requested)} requested seeds still failed calibration. "
            f"See {out / 'UNMATCHED_SEEDS.csv'}. Accepted rows from other seeds were preserved."
        )
    print(f"[DONE] merged master: {out / 'rate_match_parameters_by_seed.csv'}", flush=True)


if __name__ == "__main__":
    main()
