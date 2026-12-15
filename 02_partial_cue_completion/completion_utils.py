from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

SPIKE_DTYPE = np.dtype([("step", "<u4"), ("neuron_id", "<u4")])
CONDITION_ORDER = ["Raw", "Plasticity_only", "Trajectory_trained"]
CONDITION_LABELS = {
    "Raw": "Raw",
    "Plasticity_only": "Plasticity only",
    "Trajectory_trained": "Trajectory trained",
}
PREFIX_FRACTIONS = {1: 1 / 5, 2: 2 / 5, 3: 3 / 5, 4: 4 / 5}


def parse_int_list(raw: str) -> List[int]:
    out: List[int] = []
    for token in str(raw).split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            a, b = [int(x.strip()) for x in token.split("-", 1)]
            step = 1 if b >= a else -1
            out.extend(range(a, b + step, step))
        else:
            out.append(int(token))
    return list(dict.fromkeys(out))


def parse_str_list(raw: str) -> List[str]:
    return [x.strip() for x in str(raw).split(",") if x.strip()]


def safe_torch_load(path: Path) -> Dict:
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_summary_config(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(path)
    obj = safe_torch_load(path)
    if "config" not in obj:
        raise KeyError(f"summary has no config: {path}")
    return dict(obj["config"])


def replay_paths(
    results_root: Path,
    training_seed: int,
    condition: str,
    prefix: int,
    replay_seed: int,
) -> Dict[str, Path]:
    exp_dir = results_root / f"Seed{int(training_seed)}" / condition
    suffix = f"_prefix{int(prefix)}_rp{int(replay_seed)}"
    return {
        "exp_dir": exp_dir,
        "spikes": exp_dir / f"Spikes{suffix}.bin",
        "summary": exp_dir / f"summary{suffix}.pt",
        "suffix": Path(suffix),
    }


def discover_training_seeds(results_root: Path, conditions: Sequence[str]) -> List[int]:
    seeds: List[int] = []
    if not results_root.exists():
        return seeds
    for p in results_root.glob("Seed*"):
        if not p.is_dir():
            continue
        try:
            seed = int(p.name[4:])
        except ValueError:
            continue
        if any((p / c).exists() for c in conditions):
            seeds.append(seed)
    return sorted(set(seeds))


def resolve_replay_seeds(raw: str, training_seed: int) -> List[int]:
    if str(raw).strip().lower() == "paired":
        return [int(training_seed)]
    return parse_int_list(raw)


def make_prefix_masks_1d(
    *,
    n_bins: int,
    input_cycle: int,
    phase_dur: int,
    bin_steps: int,
    prefix: int,
    n_segments: int = 5,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Match input_gen.make_prefix_occluded_tracks exactly at bin centers."""
    if input_cycle % phase_dur != 0:
        raise ValueError(f"input_cycle={input_cycle} is not divisible by phase_dur={phase_dur}")
    n_positions = input_cycle // phase_dur
    centers = (np.arange(n_bins, dtype=float) + 0.5) * bin_steps
    position_idx = np.floor(centers / phase_dur).astype(int)
    position_idx = np.clip(position_idx, 0, n_positions - 1)
    seg_size = n_positions / float(n_segments)
    segment = np.clip(np.floor(position_idx / seg_size).astype(int), 0, n_segments - 1) + 1
    visible = segment <= int(prefix)
    hidden = ~visible
    counts = [int(np.sum(segment == s)) for s in range(1, n_segments + 1)]
    info = {
        "n_positions": int(n_positions),
        "segment_bin_counts": counts,
        "visible_bins": int(visible.sum()),
        "hidden_bins": int(hidden.sum()),
        "cue_bin": int(visible.sum()),
    }
    return visible, hidden, info


def sparse_spikes_to_trial_counts(
    spikes_path: Path,
    *,
    grid_size: int,
    pool_size: int,
    stable_since: int,
    input_cycle: int,
    steps: int,
    bin_steps: int,
) -> np.ndarray:
    """Return trials x pooled units x within-cycle bins as float32 spike counts."""
    if input_cycle % bin_steps != 0:
        raise ValueError(f"input_cycle={input_cycle} is not divisible by bin_steps={bin_steps}")
    n_trials = (steps - stable_since) // input_cycle
    if n_trials <= 0:
        raise ValueError(f"No complete trials in {spikes_path}")
    pool_grid = int(math.ceil(grid_size / pool_size))
    n_units = pool_grid * pool_grid
    n_bins = input_cycle // bin_steps

    rec = np.fromfile(spikes_path, dtype=SPIKE_DTYPE)
    if rec.size == 0:
        return np.zeros((n_trials, n_units, n_bins), dtype=np.float32)

    step = rec["step"].astype(np.int64, copy=False)
    nid = rec["neuron_id"].astype(np.int64, copy=False)
    rel = step - int(stable_since)
    keep = (rel >= 0) & (rel < n_trials * input_cycle) & (nid >= 0) & (nid < grid_size * grid_size)
    if not np.any(keep):
        return np.zeros((n_trials, n_units, n_bins), dtype=np.float32)

    rel = rel[keep]
    nid = nid[keep]
    trial = rel // input_cycle
    cycle_t = rel % input_cycle
    row = nid // grid_size
    col = nid % grid_size
    prow = np.minimum(row // pool_size, pool_grid - 1)
    pcol = np.minimum(col // pool_size, pool_grid - 1)
    unit = prow * pool_grid + pcol
    b = cycle_t // bin_steps

    linear = (trial * n_units + unit) * n_bins + b
    counts = np.bincount(linear, minlength=n_trials * n_units * n_bins)
    return counts.reshape(n_trials, n_units, n_bins).astype(np.float32)


def smooth_time(x: np.ndarray, sigma_bins: float) -> np.ndarray:
    if sigma_bins <= 0:
        return x.astype(np.float32, copy=False)
    from scipy.ndimage import gaussian_filter1d

    return gaussian_filter1d(x, sigma=float(sigma_bins), axis=-1, mode="nearest").astype(np.float32)


def peak_times_to_ranks(peak_t: np.ndarray, active: np.ndarray) -> np.ndarray:
    peak_t = np.asarray(peak_t, dtype=float)
    active = np.asarray(active, dtype=bool)
    ranks = np.full(peak_t.shape, np.nan, dtype=np.float32)
    units = np.where(active & np.isfinite(peak_t))[0]
    if len(units) == 0:
        return ranks
    order = units[np.argsort(peak_t[units], kind="mergesort")]
    if len(order) == 1:
        ranks[order] = 0.0
    else:
        ranks[order] = np.linspace(0.0, 1.0, len(order), dtype=np.float32)
    return ranks


def peak_rank_feature(
    activity: np.ndarray,
    *,
    min_peak_count: float,
    smooth_sigma_bins: float,
) -> np.ndarray:
    """Peak-order feature from units x time activity; inactive units are NaN."""
    if activity.ndim != 2:
        raise ValueError(f"activity must be units x time, got {activity.shape}")
    x = smooth_time(activity, smooth_sigma_bins)
    if x.shape[1] < 2:
        return np.full(x.shape[0], np.nan, dtype=np.float32)
    peak_value = np.nanmax(x, axis=1)
    active = np.isfinite(peak_value) & (peak_value >= float(min_peak_count))
    peak_t = np.full(x.shape[0], np.nan, dtype=float)
    units = np.where(active)[0]
    if len(units):
        peak_t[units] = np.nanargmax(x[units], axis=1)
    return peak_times_to_ranks(peak_t, active)


def select_split_half_order(
    trial_counts: np.ndarray,
    epoch_mask: np.ndarray,
    *,
    k: int,
    min_peak_count: float,
    max_peak_diff_frac: float,
    smooth_sigma_bins: float,
) -> Dict[str, np.ndarray | float | int]:
    """Select stable sequence units using odd/even trial peak agreement."""
    if trial_counts.ndim != 3:
        raise ValueError(f"trial_counts must be trials x units x bins, got {trial_counts.shape}")
    idx = np.where(epoch_mask)[0]
    if len(idx) < 2:
        return {"order": np.array([], dtype=int), "rank": np.array([], dtype=np.float32)}

    n_trials = trial_counts.shape[0]
    a_idx = np.arange(0, n_trials, 2)
    b_idx = np.arange(1, n_trials, 2)
    if len(a_idx) == 0 or len(b_idx) == 0:
        half = n_trials // 2
        a_idx = np.arange(0, max(1, half))
        b_idx = np.arange(max(1, half), n_trials)
    if len(b_idx) == 0:
        b_idx = a_idx.copy()

    full = smooth_time(trial_counts[:, :, idx].mean(axis=0), smooth_sigma_bins)
    a = smooth_time(trial_counts[a_idx][:, :, idx].mean(axis=0), smooth_sigma_bins)
    b = smooth_time(trial_counts[b_idx][:, :, idx].mean(axis=0), smooth_sigma_bins)

    amp_full = np.nanmax(full, axis=1)
    amp_a = np.nanmax(a, axis=1)
    amp_b = np.nanmax(b, axis=1)
    active = (
        np.isfinite(amp_full)
        & np.isfinite(amp_a)
        & np.isfinite(amp_b)
        & (amp_full >= min_peak_count)
        & (amp_a >= min_peak_count)
        & (amp_b >= min_peak_count)
    )
    peak_full = np.full(full.shape[0], np.nan, dtype=float)
    peak_a = np.full(full.shape[0], np.nan, dtype=float)
    peak_b = np.full(full.shape[0], np.nan, dtype=float)
    units = np.where(active)[0]
    if len(units):
        peak_full[units] = np.nanargmax(full[units], axis=1)
        peak_a[units] = np.nanargmax(a[units], axis=1)
        peak_b[units] = np.nanargmax(b[units], axis=1)

    denom = max(1, len(idx) - 1)
    peak_diff = np.abs(peak_a - peak_b) / denom
    reliable = active & np.isfinite(peak_diff) & (peak_diff <= max_peak_diff_frac)
    score = np.full(full.shape[0], -np.inf, dtype=float)
    score[active] = np.sqrt(np.maximum(amp_a[active], 0) * np.maximum(amp_b[active], 0)) / (
        0.02 + np.nan_to_num(peak_diff[active], nan=1.0)
    )

    candidates = np.where(reliable)[0]
    if len(candidates) < min(k, 20):
        candidates = np.where(active)[0]
    if len(candidates) > k:
        candidates = candidates[np.argsort(score[candidates])[::-1][:k]]
    order = candidates[np.argsort(peak_full[candidates], kind="mergesort")]
    rank = np.linspace(0.0, 1.0, len(order), dtype=np.float32) if len(order) else np.array([], dtype=np.float32)

    split_tau = np.nan
    if len(order) >= 3:
        from scipy.stats import kendalltau

        split_tau = float(kendalltau(peak_a[order], peak_b[order]).statistic)

    return {
        "order": order.astype(int),
        "rank": rank,
        "peak_full": peak_full[order].astype(np.float32),
        "peak_diff": peak_diff[order].astype(np.float32),
        "amplitude": amp_full[order].astype(np.float32),
        "split_half_tau": split_tau,
        "n_active": int(active.sum()),
        "n_reliable": int(reliable.sum()),
    }


def pooled_unit_coordinates(grid_size: int, pool_size: int) -> np.ndarray:
    pool_grid = int(math.ceil(grid_size / pool_size))
    units = np.arange(pool_grid * pool_grid)
    r = units // pool_grid
    c = units % pool_grid
    row = np.minimum((r + 0.5) * pool_size - 0.5, grid_size - 1)
    col = np.minimum((c + 0.5) * pool_size - 0.5, grid_size - 1)
    return np.column_stack([row, col]).astype(np.float32)


def safe_kendall(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import kendalltau

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.nanstd(x[ok]) < 1e-12 or np.nanstd(y[ok]) < 1e-12:
        return np.nan
    return float(kendalltau(x[ok], y[ok]).statistic)


def sequence_geometry_metrics(
    order: np.ndarray,
    *,
    coords: np.ndarray,
    early_frac: float = 0.25,
    local_lag_frac: float = 0.10,
) -> Dict[str, float]:
    """Compute global and local cue-off sequence alignment.

    early_late_alignment compares the displacement from the earliest-firing
    quarter to the latest-firing quarter with the trained direction.

    local_displacement_alignment evaluates every local step in the ordered
    sequence. For a fixed rank lag Delta r, it computes the displacement from
    unit i to unit i + Delta r and averages the cosine with the trained
    direction over all valid i. Delta r is set to local_lag_frac * K.
    """
    order = np.asarray(order, dtype=int)
    out = {
        "K": int(len(order)),
        "early_late_alignment": np.nan,
        "local_displacement_alignment": np.nan,
        "local_rank_lag": 0,
        "n_local_displacements": 0,
    }
    if len(order) < 3:
        return out

    xy = coords[order].astype(float)
    train_vec = np.array([1.0, 1.0], dtype=float)
    train_vec /= np.linalg.norm(train_vec)

    q = max(1, int(round(len(order) * early_frac)))
    early = xy[:q].mean(axis=0)
    late = xy[-q:].mean(axis=0)
    disp = late - early
    if np.linalg.norm(disp) > 1e-12:
        out["early_late_alignment"] = float(
            np.dot(disp / np.linalg.norm(disp), train_vec)
        )

    lag = max(1, int(round(len(order) * local_lag_frac)))
    out["local_rank_lag"] = int(lag)
    if len(order) > lag:
        local_disp = xy[lag:] - xy[:-lag]
        local_norm = np.linalg.norm(local_disp, axis=1)
        valid = local_norm > 1e-12
        out["n_local_displacements"] = int(np.sum(valid))
        if np.any(valid):
            local_unit = local_disp[valid] / local_norm[valid, None]
            out["local_displacement_alignment"] = float(
                np.mean(local_unit @ train_vec)
            )
    return out


def bootstrap_ci(values: Iterable[float], *, n_boot: int = 5000, seed: int = 0) -> Tuple[float, float, float]:
    x = np.asarray(list(values), dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    med = float(np.median(x))
    if len(x) == 1:
        return med, med, med
    rng = np.random.default_rng(seed)
    boots = np.median(rng.choice(x, size=(n_boot, len(x)), replace=True), axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return med, float(lo), float(hi)


def save_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
