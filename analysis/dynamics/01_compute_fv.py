"""Compute spontaneous--evoked fractional variance for matched circuit conditions."""
from __future__ import annotations

from pathlib import Path
import argparse
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List

import numpy as np
import pandas as pd

from analysis_utils import (
    load_trial_average_spikes,
    paired_sample_paths,
    parse_seeds,
    sample_pair_exists,
)

DEFAULT_EXPERIMENTS = "Raw,Plasticity_only,Trajectory_trained"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=str, default=str(Path(__file__).resolve().parents[2] / "results"))
    parser.add_argument("--seeds", type=str, default="auto")
    parser.add_argument("--exp-names", type=str, default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--sigma-ms", type=float, default=5.0)
    parser.add_argument("--dt-ms", type=float, default=0.1)
    parser.add_argument("--max-components", type=int, default=10)
    parser.add_argument("--n-neuron-shuffles", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--ngpus", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--svd-seed", type=int, default=0)
    return parser.parse_args()


def gaussian_filter1d(input_tensor, sigma_steps: float):
    import torch
    import torch.nn.functional as F

    if sigma_steps <= 0:
        return input_tensor
    radius = int(4 * sigma_steps + 0.5)
    x = torch.arange(-radius, radius + 1, device=input_tensor.device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (x / sigma_steps) ** 2)
    kernel = (kernel / kernel.sum()).view(1, 1, -1).repeat(input_tensor.shape[1], 1, 1)
    padded = F.pad(input_tensor, (radius, radius), mode="reflect")
    return F.conv1d(padded, kernel, groups=input_tensor.shape[1])


def _pca_basis(x, k: int, q_extra: int, svd_seed: int):
    import torch

    q = min(k + q_extra, x.shape[0], x.shape[1])
    torch.manual_seed(svd_seed)
    if x.device.type == "cuda":
        torch.cuda.manual_seed_all(svd_seed)
    u, s, _ = torch.svd_lowrank(x, q=q)
    return u[:, :k], s


def compute_fv_for_pair(paths: Dict[str, str], args: argparse.Namespace, device_name: str) -> Dict:
    import torch

    evoked_np, tracks_cfg = load_trial_average_spikes(paths["tracks_summary"], paths["tracks_spikes"])
    spont_np, none_cfg = load_trial_average_spikes(paths["none_summary"], paths["none_spikes"])
    if evoked_np.shape != spont_np.shape:
        raise ValueError(f"Shape mismatch: evoked={evoked_np.shape}, spontaneous={spont_np.shape}")

    device = torch.device(device_name if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    sigma_steps = args.sigma_ms / args.dt_ms
    k = min(args.max_components, evoked_np.shape[0], evoked_np.shape[1])

    evoked = torch.from_numpy(evoked_np).to(device=device, dtype=torch.float32).unsqueeze(0)
    evoked = gaussian_filter1d(evoked, sigma_steps).squeeze(0)
    evoked = evoked - evoked.mean(dim=1, keepdim=True)
    w_ev, s_ev = _pca_basis(evoked, k=k, q_extra=8, svd_seed=args.svd_seed)
    evoked_total = torch.sum(evoked**2).clamp_min(1e-12)
    evoked_exp_ratio = (torch.sum(s_ev[:k] ** 2) / evoked_total).item()

    spontaneous = torch.from_numpy(spont_np).to(device=device, dtype=torch.float32).unsqueeze(0)
    spontaneous = gaussian_filter1d(spontaneous, sigma_steps).squeeze(0)
    # Center spontaneous activity around its own temporal mean. This makes FV a
    # subspace-orientation measure rather than a mixture of orientation and mean offset.
    spontaneous = spontaneous - spontaneous.mean(dim=1, keepdim=True)

    _, s_sp = _pca_basis(spontaneous, k=k, q_extra=8, svd_seed=args.svd_seed + 1)
    denominator = torch.sum(s_sp[:k] ** 2).clamp_min(1e-12)
    numerator = torch.sum((w_ev.T @ spontaneous) ** 2)
    fv = (numerator / denominator).item()
    spontaneous_self_ratio = (denominator / torch.sum(spontaneous**2).clamp_min(1e-12)).item()

    shuffle_values: List[float] = []
    if args.n_neuron_shuffles > 0:
        generator = torch.Generator(device=device)
        # A seed-specific offset is supplied by the worker through paths metadata.
        generator.manual_seed(int(paths["analysis_seed"]) + 100_003)
        for _ in range(args.n_neuron_shuffles):
            perm = torch.randperm(w_ev.shape[0], generator=generator, device=device)
            w_perm = w_ev[perm]
            shuffle_num = torch.sum((w_perm.T @ spontaneous) ** 2)
            shuffle_values.append((shuffle_num / denominator).item())

    shuffle_arr = np.asarray(shuffle_values, dtype=float)
    shuffle_mean = float(np.mean(shuffle_arr)) if shuffle_arr.size else np.nan
    shuffle_q95 = float(np.quantile(shuffle_arr, 0.95)) if shuffle_arr.size else np.nan
    shuffle_p = (
        float((1 + np.sum(shuffle_arr >= fv)) / (shuffle_arr.size + 1))
        if shuffle_arr.size
        else np.nan
    )

    del evoked_np, spont_np, evoked, spontaneous, w_ev, s_ev, s_sp
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "fv": float(fv),
        "neuron_shuffle_mean": shuffle_mean,
        "neuron_shuffle_q95": shuffle_q95,
        "neuron_shuffle_empirical_p": shuffle_p,
        "evoked_topk_exp_ratio": float(evoked_exp_ratio),
        "spontaneous_topk_exp_ratio": float(spontaneous_self_ratio),
        "n_tracks_trials": int((tracks_cfg["steps"] - tracks_cfg["stable_since"]) // tracks_cfg["input_cycle"]),
        "n_none_trials": int((none_cfg["steps"] - none_cfg["stable_since"]) // none_cfg["input_cycle"]),
        "input_cycle": int(tracks_cfg["input_cycle"]),
        "sigma_ms": float(args.sigma_ms),
        "max_components": int(k),
    }


def _worker(task: Dict, args: argparse.Namespace) -> Dict:
    print(f"[RUN] Seed {task['seed']} {task['exp_name']} on {task['device_name']}", flush=True)
    result = compute_fv_for_pair(task["paths"], args, task["device_name"])
    row = {"seed": task["seed"], "exp_name": task["exp_name"], **result}
    print(f"[DONE] Seed {task['seed']} {task['exp_name']}: FV={result['fv']:.4f}", flush=True)
    return row


def main() -> None:
    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        pass

    args = parse_args()
    exp_names = [x.strip() for x in args.exp_names.split(",") if x.strip()]
    if args.output_dir is None:
        args.output_dir = os.path.join(args.results_root, "dynamics")
    os.makedirs(args.output_dir, exist_ok=True)

    seeds = parse_seeds(args.seeds, args.results_root, exp_names)
    tasks: List[Dict] = []
    for exp_name in exp_names:
        for seed in seeds:
            if not sample_pair_exists(args.results_root, seed, exp_name):
                print(f"[SKIP] Seed {seed} {exp_name}: incomplete replay pair", flush=True)
                continue
            paths = paired_sample_paths(args.results_root, seed, exp_name)
            paths["analysis_seed"] = seed + 10_000 * exp_names.index(exp_name)
            tasks.append({"seed": seed, "exp_name": exp_name, "paths": paths})

    if not tasks:
        raise RuntimeError("No complete track/no-input replay pairs were found.")

    if args.device.startswith("cuda"):
        n_devices = max(1, args.ngpus)
        max_workers = min(n_devices, len(tasks))
        for index, task in enumerate(tasks):
            task["device_name"] = f"cuda:{index % n_devices}"
    else:
        max_workers = min(max(1, args.workers), len(tasks))
        for task in tasks:
            task["device_name"] = "cpu"

    rows: List[Dict] = []
    print(f"[BATCH] tasks={len(tasks)}, workers={max_workers}, device={args.device}", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_worker, task, args) for task in tasks]
        for future in as_completed(futures):
            rows.append(future.result())

    order = {name: i for i, name in enumerate(exp_names)}
    metrics = pd.DataFrame(rows)
    metrics["_order"] = metrics["exp_name"].map(order)
    metrics = metrics.sort_values(["seed", "_order"]).drop(columns="_order")
    out = os.path.join(args.output_dir, "pca_metrics.csv")
    metrics.to_csv(out, index=False)
    print(f"[DONE] Saved {out}")


if __name__ == "__main__":
    main()
