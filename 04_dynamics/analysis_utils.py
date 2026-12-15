from __future__ import annotations

import os
from typing import Dict, Iterable, List, Tuple

import numpy as np

SPIKE_DTYPE = np.dtype([("step", "<u4"), ("neuron_id", "<u4")])


def load_summary(summary_path: str) -> Dict:
    import torch

    try:
        return torch.load(summary_path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(summary_path, map_location="cpu")


def paired_sample_paths(results_root: str, seed: int, exp_name: str) -> Dict[str, str]:
    exp_dir = os.path.join(results_root, f"Seed{seed}", exp_name)
    return {
        "exp_dir": exp_dir,
        "tracks_summary": os.path.join(exp_dir, "summary_tracks.pt"),
        "tracks_spikes": os.path.join(exp_dir, "Spikes_tracks.bin"),
        "none_summary": os.path.join(exp_dir, "summary_none.pt"),
        "none_spikes": os.path.join(exp_dir, "Spikes_none.bin"),
    }


def sample_pair_exists(results_root: str, seed: int, exp_name: str) -> bool:
    paths = paired_sample_paths(results_root, seed, exp_name)
    required = ("tracks_summary", "tracks_spikes", "none_summary", "none_spikes")
    return all(os.path.exists(paths[key]) for key in required)


def discover_available_seeds(results_root: str, exp_names: Iterable[str]) -> List[int]:
    if not os.path.isdir(results_root):
        return []
    exp_names = list(exp_names)
    seeds: List[int] = []
    for name in os.listdir(results_root):
        if not name.startswith("Seed"):
            continue
        try:
            seed = int(name[4:])
        except ValueError:
            continue
        if any(sample_pair_exists(results_root, seed, exp) for exp in exp_names):
            seeds.append(seed)
    return sorted(seeds)


def parse_seeds(raw: str | None, results_root: str, exp_names: Iterable[str]) -> List[int]:
    if raw is None or raw.strip().lower() == "auto":
        return discover_available_seeds(results_root, exp_names)

    seeds: List[int] = []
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


def replay_shape_from_summary(summary_path: str) -> Tuple[Dict, int, int, int, int]:
    summary = load_summary(summary_path)
    cfg = summary.get("config", {})
    stable_since = int(cfg.get("stable_since", 1500))
    input_cycle = int(cfg["input_cycle"])
    steps = int(cfg["steps"])
    grid_size = int(cfg.get("grid_size", 250))
    n_neurons = int(cfg.get("n_neurons", grid_size**2))
    n_trials = (steps - stable_since) // input_cycle
    if n_trials <= 0:
        raise ValueError(f"No evaluation trials after stabilization: {summary_path}")
    return cfg, n_trials, input_cycle, n_neurons, stable_since


def load_trial_average_spikes(summary_path: str, spikes_path: str) -> Tuple[np.ndarray, Dict]:
    """Return trial-averaged spike counts as [neurons, time].

    This avoids materializing [trials, time, neurons], which is several GB for
    the 250x250 circuit.
    """
    cfg, n_trials, input_cycle, n_neurons, stable_since = replay_shape_from_summary(summary_path)
    avg = np.zeros((n_neurons, input_cycle), dtype=np.float32)

    spikes = np.fromfile(spikes_path, dtype=SPIKE_DTYPE)
    if spikes.size:
        steps_arr = spikes["step"].astype(np.int64, copy=False)
        stop = stable_since + n_trials * input_cycle
        keep = (steps_arr >= stable_since) & (steps_arr < stop)
        rel = steps_arr[keep] - stable_since
        time_idx = rel % input_cycle
        neuron_idx = spikes["neuron_id"][keep].astype(np.int64, copy=False)
        np.add.at(avg, (neuron_idx, time_idx), np.float32(1.0 / n_trials))
    return avg, cfg


def load_pooled_trial_spikes(
    summary_path: str,
    spikes_path: str,
    pool_size: int = 5,
    bin_steps: int = 10,
) -> Tuple[np.ndarray, Dict]:
    """Return pooled spike counts as [trials, pooled_units, time_bins]."""
    cfg, n_trials, input_cycle, n_neurons, stable_since = replay_shape_from_summary(summary_path)
    grid_size = int(cfg.get("grid_size", round(np.sqrt(n_neurons))))
    if grid_size * grid_size != n_neurons:
        raise ValueError("Pooled event analysis requires a square lattice.")
    if grid_size % pool_size != 0:
        raise ValueError(f"grid_size={grid_size} is not divisible by pool_size={pool_size}")

    pooled_side = grid_size // pool_size
    n_units = pooled_side**2
    n_bins = int(np.ceil(input_cycle / bin_steps))
    counts = np.zeros((n_trials, n_units, n_bins), dtype=np.float32)

    spikes = np.fromfile(spikes_path, dtype=SPIKE_DTYPE)
    if spikes.size:
        steps_arr = spikes["step"].astype(np.int64, copy=False)
        stop = stable_since + n_trials * input_cycle
        keep = (steps_arr >= stable_since) & (steps_arr < stop)
        rel = steps_arr[keep] - stable_since
        trial_idx = rel // input_cycle
        bin_idx = (rel % input_cycle) // bin_steps
        neuron_idx = spikes["neuron_id"][keep].astype(np.int64, copy=False)
        row = neuron_idx // grid_size
        col = neuron_idx % grid_size
        pooled_idx = (row // pool_size) * pooled_side + (col // pool_size)
        np.add.at(counts, (trial_idx, pooled_idx, bin_idx), 1.0)

    cfg = dict(cfg)
    cfg.update(
        {
            "n_trials_loaded": n_trials,
            "pool_size": pool_size,
            "pooled_side": pooled_side,
            "bin_steps": bin_steps,
            "n_bins": n_bins,
        }
    )
    return counts, cfg
