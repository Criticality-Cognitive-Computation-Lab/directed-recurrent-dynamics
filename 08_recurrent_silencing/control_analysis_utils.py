from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SPIKE_DTYPE = np.dtype([("step", "<u4"), ("neuron_id", "<u4")])
CONTROL_VERSION = "per_seed_stochastic_drive_v3"


def safe_torch_load(path: Path) -> Dict:
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_summary(path: Path) -> Dict:
    obj = safe_torch_load(path)
    if not isinstance(obj, dict) or "config" not in obj:
        raise KeyError(f"missing config: {path}")
    return obj


def load_cfg(path: Path) -> Dict:
    return dict(load_summary(path)["config"])


def parse_ints(raw: str) -> List[int]:
    out: List[int] = []
    for token in str(raw).split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            a, b = [int(x) for x in token.split("-", 1)]
            step = 1 if b >= a else -1
            out.extend(range(a, b + step, step))
        else:
            out.append(int(token))
    return list(dict.fromkeys(out))


def cue_offset_from_cfg(cfg: Dict) -> int:
    cue = cfg.get("cue_offset_steps")
    if cue is not None:
        return int(cue)
    prefix = int(
        cfg.get(
            "visible_prefix_segments",
            str(cfg.get("input_type", "prefix1")).lower().replace("_", "").replace("prefix", "") or 1,
        )
    )
    phase = int(cfg.get("phase_dur", 20))
    n_segments = int(cfg.get("n_trajectory_segments", 5))
    cycle = int(cfg["input_cycle"])
    n_positions = cycle // phase
    segment_size = n_positions / float(n_segments)
    visible_positions = sum(
        1 for k in range(n_positions) if min(int(k / segment_size), n_segments - 1) + 1 <= prefix
    )
    return int(visible_positions * phase)


def validate_control_output(
    summary_path: Path,
    spikes_path: Path,
    *,
    expected_seed: int,
    expected_prefix: int,
    expected_mode: str,
    expected_drive_mean_e: float | None = None,
    expected_drive_mean_i: float | None = None,
    expected_drive_log_sigma: float | None = None,
) -> Tuple[bool, str]:
    if not summary_path.exists() or not spikes_path.exists():
        return False, "missing output"
    if spikes_path.stat().st_size <= 0:
        return False, "empty spike file"
    try:
        obj = load_summary(summary_path)
        cfg = dict(obj["config"])
        control = dict(obj.get("control", {}))
        if control.get("version") != CONTROL_VERSION:
            return False, f"control version {control.get('version')} != {CONTROL_VERSION}"
        if int(cfg.get("random_seed", -1)) != int(expected_seed):
            return False, f"seed {cfg.get('random_seed')} != {expected_seed}"
        if int(cfg.get("visible_prefix_segments", -1)) != int(expected_prefix):
            return False, f"prefix {cfg.get('visible_prefix_segments')} != {expected_prefix}"
        if str(control.get("mode")) != str(expected_mode):
            return False, f"mode {control.get('mode')} != {expected_mode}"
        stable = int(cfg.get("stable_since", 1500))
        cycle = int(cfg["input_cycle"])
        steps = int(cfg["steps"])
        if steps != stable + cycle:
            return False, f"not one independent trial: stable={stable}, cycle={cycle}, steps={steps}"
        if expected_drive_mean_e is not None and not np.isclose(
            float(control.get("drive_mean_e", np.nan)), float(expected_drive_mean_e), atol=1e-8
        ):
            return False, "drive_mean_e mismatch"
        if expected_drive_mean_i is not None and not np.isclose(
            float(control.get("drive_mean_i", np.nan)), float(expected_drive_mean_i), atol=1e-8
        ):
            return False, "drive_mean_i mismatch"
        if expected_drive_log_sigma is not None and not np.isclose(
            float(control.get("drive_log_sigma", np.nan)), float(expected_drive_log_sigma), atol=1e-8
        ):
            return False, "drive_log_sigma mismatch"
    except Exception as exc:
        return False, f"invalid summary: {type(exc).__name__}: {exc}"
    return True, "complete"


def epoch_rates(summary: Path, spikes: Path) -> Dict[str, float]:
    cfg = load_cfg(summary)
    grid = int(cfg.get("grid_size", 250))
    stable = int(cfg.get("stable_since", 1500))
    cycle = int(cfg["input_cycle"])
    steps = int(cfg["steps"])
    if steps != stable + cycle:
        raise ValueError(f"expected one trial: {summary}")
    cue = cue_offset_from_cfg(cfg)
    dt_seconds = float(cfg.get("dt", 0.1)) / 1000.0
    rec = np.fromfile(spikes, dtype=SPIKE_DTYPE)
    step = rec["step"].astype(np.int64, copy=False)
    nid = rec["neuron_id"].astype(np.int64, copy=False)
    rel = step - stable
    valid = (rel >= 0) & (rel < cycle) & (nid < grid * grid)
    rel = rel[valid]
    nid = nid[valid]
    row = nid // grid
    col = nid % grid
    inhibitory = ((row & 1) == 1) & ((col & 1) == 1)
    n_i = (grid // 2) * (grid // 2)
    n_e = grid * grid - n_i
    out: Dict[str, float] = {}
    for name, temporal, duration_steps in (
        ("cue_on", rel < cue, cue),
        ("cue_off", rel >= cue, cycle - cue),
    ):
        duration = duration_steps * dt_seconds
        out[f"{name}_e_rate"] = float(np.sum(temporal & (~inhibitory)) / (n_e * duration))
        out[f"{name}_i_rate"] = float(np.sum(temporal & inhibitory) / (n_i * duration))
    return out


def cue_on_spike_signature(summary: Path, spikes: Path) -> np.ndarray:
    cfg = load_cfg(summary)
    stable = int(cfg.get("stable_since", 1500))
    cue = cue_offset_from_cfg(cfg)
    rec = np.fromfile(spikes, dtype=SPIKE_DTYPE)
    keep = (rec["step"] >= stable) & (rec["step"] < stable + cue)
    signature = rec[keep].copy()
    if len(signature):
        order = np.lexsort((signature["neuron_id"], signature["step"]))
        signature = signature[order]
    return signature


def spike_signature_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 and len(b) == 0:
        return 1.0
    aa = set(zip(a["step"].tolist(), a["neuron_id"].tolist()))
    bb = set(zip(b["step"].tolist(), b["neuron_id"].tolist()))
    union = aa | bb
    return float(len(aa & bb) / len(union)) if union else 1.0


def load_pooled_single_trial(
    summary: Path,
    spikes: Path,
    *,
    pool_size: int = 5,
    bin_steps: int = 20,
) -> Tuple[np.ndarray, Dict]:
    cfg = load_cfg(summary)
    grid = int(cfg.get("grid_size", 250))
    stable = int(cfg.get("stable_since", 1500))
    cycle = int(cfg["input_cycle"])
    steps = int(cfg["steps"])
    if steps != stable + cycle:
        raise ValueError(f"expected exactly one trial in {summary}")
    if cycle % bin_steps:
        raise ValueError(f"cycle {cycle} not divisible by bin_steps {bin_steps}")
    pg = math.ceil(grid / pool_size)
    n_units = pg * pg
    n_bins = cycle // bin_steps
    rec = np.fromfile(spikes, dtype=SPIKE_DTYPE)
    out = np.zeros((n_units, n_bins), dtype=np.float32)
    if len(rec):
        step = rec["step"].astype(np.int64, copy=False)
        nid = rec["neuron_id"].astype(np.int64, copy=False)
        rel = step - stable
        keep = (rel >= 0) & (rel < cycle) & (nid < grid * grid)
        rel = rel[keep]
        nid = nid[keep]
        t = rel // bin_steps
        row = nid // grid
        col = nid % grid
        unit = np.minimum(row // pool_size, pg - 1) * pg + np.minimum(col // pool_size, pg - 1)
        linear = unit * n_bins + t
        out = np.bincount(linear, minlength=n_units * n_bins).reshape(n_units, n_bins).astype(np.float32)
    return out, cfg


def prefix_mask_info(
    cfg: Dict,
    prefix: int,
    *,
    phase_dur: int = 20,
    bin_steps: int = 20,
    n_segments: int = 5,
):
    cycle = int(cfg["input_cycle"])
    n_positions = cycle // phase_dur
    n_bins = cycle // bin_steps
    centers = (np.arange(n_bins) + 0.5) * bin_steps
    pos_idx = np.minimum((centers // phase_dur).astype(int), n_positions - 1)
    segment_size = n_positions / float(n_segments)
    segment = np.minimum((pos_idx / segment_size).astype(int), n_segments - 1) + 1
    visible = segment <= int(prefix)
    return visible, ~visible, pos_idx, n_positions


def bootstrap_median(values: np.ndarray, *, seed: int, n_boot: int = 10000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(values), size=(n_boot, len(values)))
    samples = np.median(values[index], axis=1)
    return float(np.median(values)), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def paired_signflip(values: np.ndarray, *, seed: int, alternative: str = "greater", n_perm: int = 200000) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan
    observed = float(np.mean(values))
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_perm, len(values)))
    perm = np.mean(signs * values[None, :], axis=1)
    if alternative == "greater":
        return float((1 + np.sum(perm >= observed)) / (n_perm + 1))
    if alternative == "less":
        return float((1 + np.sum(perm <= observed)) / (n_perm + 1))
    return float((1 + np.sum(np.abs(perm) >= abs(observed))) / (n_perm + 1))
