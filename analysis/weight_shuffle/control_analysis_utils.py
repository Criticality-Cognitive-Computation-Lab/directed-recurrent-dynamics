from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import math

import numpy as np

SPIKE_DTYPE = np.dtype([('step', '<u4'), ('neuron_id', '<u4')])


def safe_torch_load(path: Path) -> Dict:
    import torch
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def load_cfg(path: Path) -> Dict:
    obj = safe_torch_load(path)
    if 'config' not in obj:
        raise KeyError(f'missing config: {path}')
    return dict(obj['config'])


def parse_ints(raw: str) -> List[int]:
    out: List[int] = []
    for token in str(raw).split(','):
        token = token.strip()
        if not token:
            continue
        if '-' in token:
            a, b = [int(x) for x in token.split('-', 1)]
            step = 1 if b >= a else -1
            out.extend(range(a, b + step, step))
        else:
            out.append(int(token))
    return list(dict.fromkeys(out))


def load_trial_average(summary: Path, spikes: Path) -> Tuple[np.ndarray, Dict]:
    cfg = load_cfg(summary)
    stable = int(cfg.get('stable_since', 1500))
    cycle = int(cfg['input_cycle'])
    steps = int(cfg['steps'])
    n = int(cfg.get('n_neurons', int(cfg.get('grid_size', 250)) ** 2))
    trials = (steps - stable) // cycle
    if trials <= 0:
        raise ValueError(f'no complete trials: {summary}')
    x = np.zeros((n, cycle), dtype=np.float32)
    rec = np.fromfile(spikes, dtype=SPIKE_DTYPE)
    if len(rec):
        s = rec['step'].astype(np.int64, copy=False)
        keep = (s >= stable) & (s < stable + trials * cycle)
        rel = s[keep] - stable
        nid = rec['neuron_id'][keep].astype(np.int64, copy=False)
        np.add.at(x, (nid, rel % cycle), np.float32(1.0 / trials))
    return x, cfg


def load_pooled_replay_average(
    summary: Path,
    spikes: Path,
    *,
    pool_size: int = 5,
    bin_steps: int = 20,
) -> Tuple[np.ndarray, Dict]:
    """Return pooled units x time bins, averaged across cycles in one replay file."""
    cfg = load_cfg(summary)
    grid = int(cfg.get('grid_size', 250))
    stable = int(cfg.get('stable_since', 1500))
    cycle = int(cfg['input_cycle'])
    steps = int(cfg['steps'])
    rounds = (steps - stable) // cycle
    if cycle % bin_steps:
        raise ValueError(f'cycle {cycle} not divisible by bin_steps {bin_steps}')
    pg = math.ceil(grid / pool_size)
    n_units = pg * pg
    n_bins = cycle // bin_steps
    out = np.zeros((n_units, n_bins), dtype=np.float32)
    rec = np.fromfile(spikes, dtype=SPIKE_DTYPE)
    if len(rec):
        s = rec['step'].astype(np.int64, copy=False)
        nid = rec['neuron_id'].astype(np.int64, copy=False)
        rel = s - stable
        keep = (rel >= 0) & (rel < rounds * cycle) & (nid < grid * grid)
        rel = rel[keep]
        nid = nid[keep]
        t = (rel % cycle) // bin_steps
        row = nid // grid
        col = nid % grid
        unit = np.minimum(row // pool_size, pg - 1) * pg + np.minimum(col // pool_size, pg - 1)
        lin = unit * n_bins + t
        out = np.bincount(lin, minlength=n_units * n_bins).reshape(n_units, n_bins).astype(np.float32)
        out /= float(rounds)
    return out, cfg


def prefix_mask_info(cfg: Dict, prefix: int, *, phase_dur: int = 20, bin_steps: int = 20, n_segments: int = 5):
    cycle = int(cfg['input_cycle'])
    n_positions = cycle // phase_dur
    n_bins = cycle // bin_steps
    centers = (np.arange(n_bins) + 0.5) * bin_steps
    pos = np.floor(centers / phase_dur).astype(int)
    pos = np.clip(pos, 0, n_positions - 1)
    seg_size = n_positions / float(n_segments)
    seg = np.clip(np.floor(pos / seg_size).astype(int), 0, n_segments - 1) + 1
    vis = seg <= prefix
    return vis, ~vis, pos, n_positions


def paired_signflip(diff: np.ndarray, *, n_perm: int = 100000, seed: int = 0, alternative: str = 'greater') -> float:
    x = np.asarray(diff, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    obs = float(np.mean(x))
    rng = np.random.default_rng(seed)
    count = 0
    batch = 5000
    done = 0
    while done < n_perm:
        b = min(batch, n_perm - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(b, len(x)))
        vals = np.mean(signs * x[None, :], axis=1)
        if alternative == 'greater':
            count += int(np.sum(vals >= obs))
        elif alternative == 'less':
            count += int(np.sum(vals <= obs))
        else:
            count += int(np.sum(np.abs(vals) >= abs(obs)))
        done += b
    return (count + 1) / (n_perm + 1)


def bootstrap_median(diff: np.ndarray, *, n_boot: int = 10000, seed: int = 0):
    x = np.asarray(diff, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    med = float(np.median(x))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boot = np.median(x[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return med, float(lo), float(hi)
