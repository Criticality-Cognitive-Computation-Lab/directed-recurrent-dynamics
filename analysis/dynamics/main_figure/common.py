#!/usr/bin/env python3
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

SPIKE_DTYPE = np.dtype([("step", "<u4"), ("neuron_id", "<u4")])
CONDITION_ORDER = ["Raw", "Plasticity_only", "Trajectory_trained"]
DISPLAY_NAMES = {
    "Raw": "Raw",
    "Plasticity_only": "Plasticity only",
    "Trajectory_trained": "Trajectory trained",
}
COLORS = {
    "Raw": "#8F8F8F",
    "Plasticity_only": "#5B7DB8",
    "Trajectory_trained": "#F2A900",
}


def parse_int_spec(raw: str | None) -> List[int]:
    if raw is None:
        return []
    values: List[int] = []
    for token in str(raw).replace(" ", ",").split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start, stop = [int(x.strip()) for x in token.split("-", 1)]
            step = 1 if stop >= start else -1
            values.extend(range(start, stop + step, step))
        else:
            values.append(int(token))
    return list(dict.fromkeys(values))


def parse_str_spec(raw: str | None) -> List[str]:
    return [x.strip() for x in str(raw or "").split(",") if x.strip()]


def safe_torch_load(path: str | os.PathLike) -> Dict:
    import torch

    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict):
        raise TypeError(f"Expected a dict in {path}; found {type(obj)!r}")
    return obj


def summary_config(path: str | os.PathLike) -> Dict:
    obj = safe_torch_load(path)
    cfg = obj.get("config")
    if not isinstance(cfg, dict):
        raise KeyError(f"No config dictionary in {path}")
    return dict(cfg)


def replay_shape(summary_path: str | os.PathLike) -> Tuple[Dict, int, int, int, int]:
    cfg = summary_config(summary_path)
    stable = int(cfg.get("stable_since", 1500))
    cycle = int(cfg["input_cycle"])
    steps = int(cfg["steps"])
    grid = int(cfg.get("grid_size", 250))
    n_neurons = int(cfg.get("n_neurons", grid * grid))
    n_trials = (steps - stable) // cycle
    if n_trials <= 0:
        raise ValueError(f"No trials after stabilization in {summary_path}")
    return cfg, n_trials, cycle, n_neurons, stable


def load_trial_average_spikes(
    summary_path: str | os.PathLike,
    spikes_path: str | os.PathLike,
) -> Tuple[np.ndarray, Dict]:
    """Return trial-averaged spike counts as [neurons, time]."""
    cfg, n_trials, cycle, n_neurons, stable = replay_shape(summary_path)
    avg = np.zeros((n_neurons, cycle), dtype=np.float32)
    spikes = np.fromfile(spikes_path, dtype=SPIKE_DTYPE)
    if spikes.size:
        step = spikes["step"].astype(np.int64, copy=False)
        stop = stable + n_trials * cycle
        keep = (step >= stable) & (step < stop)
        rel = step[keep] - stable
        time_idx = rel % cycle
        neuron_idx = spikes["neuron_id"][keep].astype(np.int64, copy=False)
        np.add.at(avg, (neuron_idx, time_idx), np.float32(1.0 / n_trials))
    return avg, cfg


def final_replay_paths(results_root: str | os.PathLike, seed: int, condition: str) -> Dict[str, str]:
    exp = Path(results_root) / f"Seed{seed}" / condition
    return {
        "tracks_summary": str(exp / "summary_tracks.pt"),
        "tracks_spikes": str(exp / "Spikes_tracks.bin"),
        "none_summary": str(exp / "summary_none.pt"),
        "none_spikes": str(exp / "Spikes_none.bin"),
    }


def checkpoint_replay_paths(
    replay_root: str | os.PathLike,
    seed: int,
    condition: str,
    round_id: int,
) -> Dict[str, str]:
    exp = Path(replay_root) / f"Seed{seed}" / condition
    return {
        "tracks_summary": str(exp / f"summary_r{round_id:04d}_tracks.pt"),
        "tracks_spikes": str(exp / f"Spikes_r{round_id:04d}_tracks.bin"),
        "none_summary": str(exp / f"summary_r{round_id:04d}_none.pt"),
        "none_spikes": str(exp / f"Spikes_r{round_id:04d}_none.bin"),
    }


def legacy_pca_replay_paths(
    results_root: str | os.PathLike,
    seed: int,
    source_condition: str,
    run_name: str,
    round_id: int,
) -> Dict[str, str]:
    """Paths for the original CMSA baseline/inertia checkpoint layout."""
    pca = Path(results_root) / f"Seed{seed}" / source_condition / run_name / "pca_data"
    return {
        "tracks_summary": str(pca / f"summary_evoked_r{round_id:04d}.pt"),
        "tracks_spikes": str(pca / f"Spikes_evoked_r{round_id:04d}.bin"),
        "none_summary": str(pca / f"summary_spont_r{round_id:04d}.pt"),
        "none_spikes": str(pca / f"Spikes_spont_r{round_id:04d}.bin"),
    }


def paths_complete(paths: Dict[str, str]) -> bool:
    return all(Path(value).is_file() and Path(value).stat().st_size > 0 for value in paths.values())


def gaussian_filter1d_torch(x, sigma_steps: float):
    import torch
    import torch.nn.functional as F

    if sigma_steps <= 0:
        return x
    radius = int(4 * sigma_steps + 0.5)
    if x.shape[-1] <= radius:
        raise ValueError(
            f"Time axis ({x.shape[-1]}) too short for Gaussian radius {radius}; "
            "reduce --sigma-ms."
        )
    grid = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (grid / sigma_steps) ** 2)
    kernel = (kernel / kernel.sum()).view(1, 1, -1).repeat(x.shape[1], 1, 1)
    padded = F.pad(x, (radius, radius), mode="reflect")
    return F.conv1d(padded, kernel, groups=x.shape[1])


def _pca_basis(x, k: int, q_extra: int, seed: int):
    import torch

    q = min(k + q_extra, x.shape[0], x.shape[1])
    torch.manual_seed(seed)
    if x.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    u, s, _ = torch.svd_lowrank(x, q=q)
    return u[:, :k], s


def compute_fv_pair(
    paths: Dict[str, str],
    *,
    device_name: str = "cuda:0",
    sigma_ms: float = 5.0,
    dt_ms: float = 0.1,
    max_components: int = 10,
    svd_seed: int = 0,
    n_neuron_shuffles: int = 0,
    analysis_seed: int = 0,
) -> Dict[str, float | int]:
    """Compute the final manuscript FV definition for one evoked/spontaneous pair."""
    import torch

    evoked_np, tracks_cfg = load_trial_average_spikes(paths["tracks_summary"], paths["tracks_spikes"])
    spontaneous_np, none_cfg = load_trial_average_spikes(paths["none_summary"], paths["none_spikes"])
    if evoked_np.shape != spontaneous_np.shape:
        raise ValueError(f"Shape mismatch: evoked={evoked_np.shape}, spontaneous={spontaneous_np.shape}")

    requested = torch.device(device_name)
    device = requested if requested.type == "cuda" and torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    sigma_steps = sigma_ms / dt_ms
    k = min(max_components, evoked_np.shape[0], evoked_np.shape[1])
    evoked = torch.from_numpy(evoked_np).to(device=device, dtype=torch.float32).unsqueeze(0)
    evoked = gaussian_filter1d_torch(evoked, sigma_steps).squeeze(0)
    evoked = evoked - evoked.mean(dim=1, keepdim=True)
    w_ev, s_ev = _pca_basis(evoked, k, 8, svd_seed)
    evoked_total = torch.sum(evoked ** 2).clamp_min(1e-12)
    evoked_ratio = (torch.sum(s_ev[:k] ** 2) / evoked_total).item()

    spontaneous = torch.from_numpy(spontaneous_np).to(device=device, dtype=torch.float32).unsqueeze(0)
    spontaneous = gaussian_filter1d_torch(spontaneous, sigma_steps).squeeze(0)
    spontaneous = spontaneous - spontaneous.mean(dim=1, keepdim=True)
    _, s_sp = _pca_basis(spontaneous, k, 8, svd_seed + 1)
    denominator = torch.sum(s_sp[:k] ** 2).clamp_min(1e-12)
    numerator = torch.sum((w_ev.T @ spontaneous) ** 2)
    fv = (numerator / denominator).item()
    spontaneous_ratio = (denominator / torch.sum(spontaneous ** 2).clamp_min(1e-12)).item()

    shuffle_values: List[float] = []
    if n_neuron_shuffles > 0:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(analysis_seed) + 100_003)
        for _ in range(n_neuron_shuffles):
            perm = torch.randperm(w_ev.shape[0], generator=generator, device=device)
            value = torch.sum((w_ev[perm].T @ spontaneous) ** 2) / denominator
            shuffle_values.append(float(value.item()))
    shuffle = np.asarray(shuffle_values, dtype=float)

    result: Dict[str, float | int] = {
        "fv": float(fv),
        "evoked_topk_exp_ratio": float(evoked_ratio),
        "spontaneous_topk_exp_ratio": float(spontaneous_ratio),
        "n_tracks_trials": int((int(tracks_cfg["steps"]) - int(tracks_cfg["stable_since"])) // int(tracks_cfg["input_cycle"])),
        "n_none_trials": int((int(none_cfg["steps"]) - int(none_cfg["stable_since"])) // int(none_cfg["input_cycle"])),
        "input_cycle": int(tracks_cfg["input_cycle"]),
        "sigma_ms": float(sigma_ms),
        "max_components": int(k),
        "neuron_shuffle_mean": float(np.mean(shuffle)) if shuffle.size else float("nan"),
        "neuron_shuffle_q95": float(np.quantile(shuffle, 0.95)) if shuffle.size else float("nan"),
        "neuron_shuffle_empirical_p": (
            float((1 + np.sum(shuffle >= fv)) / (shuffle.size + 1)) if shuffle.size else float("nan")
        ),
    }

    del evoked_np, spontaneous_np, evoked, spontaneous, w_ev, s_ev, s_sp
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def holm_adjust(pvalues: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        candidate = min(1.0, (m - rank) * p[idx])
        running = max(running, candidate)
        adjusted[idx] = running
    return adjusted


def rank_biserial_paired(a: np.ndarray, b: np.ndarray) -> float:
    from scipy import stats

    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    diff = diff[np.isfinite(diff) & (diff != 0)]
    if diff.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(diff), method="average")
    positive = float(ranks[diff > 0].sum())
    negative = float(ranks[diff < 0].sum())
    return (positive - negative) / (positive + negative)


def bootstrap_median_ci(values: np.ndarray, n_boot: int, seed: int) -> Tuple[float, float, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    med = np.empty(n_boot, dtype=float)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        stop = min(n_boot, start + chunk)
        idx = rng.integers(0, x.size, size=(stop - start, x.size))
        med[start:stop] = np.median(x[idx], axis=1)
    low, high = np.quantile(med, [0.025, 0.975])
    return float(np.median(x)), float(low), float(high)


def format_p(p: float) -> str:
    if not np.isfinite(p):
        return "p=NA"
    if p < 1e-4:
        exponent = int(math.floor(math.log10(p)))
        mantissa = p / (10 ** exponent)
        return rf"$p={mantissa:.1f}\times10^{{{exponent}}}$"
    if p < 0.001:
        return rf"$p={p:.1e}$"
    return rf"$p={p:.3f}$"


def significance_stars(p: float) -> str:
    if not np.isfinite(p):
        return "n.s."
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def apply_binomial_smoothing(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.size < 3:
        return x.copy()
    return np.convolve(np.pad(x, (1, 1), mode="edge"), np.array([0.25, 0.5, 0.25]), mode="valid")
