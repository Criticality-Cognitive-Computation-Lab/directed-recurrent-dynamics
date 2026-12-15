#!/usr/bin/env python3
"""Utilities for SNN visible/occluded peak-order sequence analysis."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Optional

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter1d
from scipy.stats import kendalltau, wilcoxon

SPIKE_DTYPE = np.dtype([("step", "u4"), ("neuron_id", "u4")])


def parse_int_list(s: str) -> List[int]:
    out: List[int] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return list(dict.fromkeys(out))


def parse_str_list(s: str) -> List[str]:
    return [x.strip() for x in str(s).split(",") if x.strip()]


def ensure_dir(path: Path | str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def safe_torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def discover_replay_seeds(decoder_dir: Path, prefix: int) -> List[int]:
    pat = re.compile(rf"^Spikes_prefix{prefix}_rp(\d+)\.bin$")
    seeds: List[int] = []
    for p in decoder_dir.glob(f"Spikes_prefix{prefix}_rp*.bin"):
        m = pat.match(p.name)
        if m:
            seeds.append(int(m.group(1)))
    return sorted(set(seeds))


def robust_percentiles(values: np.ndarray, lo=2, hi=98, fallback=(-1.0, 1.0)) -> Tuple[float, float]:
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return fallback
    vmin, vmax = np.nanpercentile(values, [lo, hi])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin >= vmax:
        return fallback
    return float(vmin), float(vmax)


def load_summary_config(summary_path: Path) -> Dict:
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)
    obj = safe_torch_load(summary_path)
    if "config" not in obj:
        raise KeyError(f"summary has no 'config': {summary_path}")
    return dict(obj["config"])


def infer_group_metadata(
    decoder_dir: Path,
    prefix: int,
    replay_seeds: Sequence[int],
    *,
    default_grid_size: int = 250,
    default_stable_since: int = 1500,
    default_phase_dur: int = 20,
) -> Dict:
    if len(replay_seeds) == 0:
        raise RuntimeError(f"No replay seeds found for prefix{prefix} in {decoder_dir}")
    s0 = int(replay_seeds[0])
    cfg = load_summary_config(decoder_dir / f"summary_prefix{prefix}_rp{s0}.pt")
    grid_size = int(cfg.get("grid_size", default_grid_size))
    stable_since = int(cfg.get("stable_since", default_stable_since))
    input_cycle = int(cfg.get("input_cycle"))
    steps = int(cfg.get("steps"))
    rounds = int(round((steps - stable_since) / input_cycle))
    return {
        "grid_size": grid_size,
        "n_neurons": int(cfg.get("n_neurons", grid_size * grid_size)),
        "stable_since": stable_since,
        "input_cycle": input_cycle,
        "steps": steps,
        "rounds": rounds,
        "phase_dur": int(default_phase_dur),
    }


def sparse_spikes_to_pooled_counts(
    spikes_path: Path,
    *,
    grid_size: int,
    pool_size: int,
    stable_since: int,
    input_cycle: int,
    rounds: int,
    bin_steps: int,
) -> np.ndarray:
    """Return one replay-condition matrix: pooled_units x within-cycle bins."""
    if not spikes_path.exists():
        raise FileNotFoundError(spikes_path)
    if input_cycle % bin_steps != 0:
        raise ValueError(f"input_cycle={input_cycle} is not divisible by bin_steps={bin_steps}")

    pool_grid = int(math.ceil(grid_size / pool_size))
    n_units = pool_grid * pool_grid
    n_bins = input_cycle // bin_steps

    rec = np.fromfile(spikes_path, dtype=SPIKE_DTYPE)
    if rec.size == 0:
        return np.zeros((n_units, n_bins), dtype=np.float32)

    step = rec["step"].astype(np.int64, copy=False)
    nid = rec["neuron_id"].astype(np.int64, copy=False)
    rel = step - int(stable_since)
    keep = (rel >= 0) & (nid >= 0) & (nid < grid_size * grid_size)
    if not np.any(keep):
        return np.zeros((n_units, n_bins), dtype=np.float32)

    rel = rel[keep]
    nid = nid[keep]
    round_idx = rel // input_cycle
    cycle_t = rel % input_cycle
    keep2 = (round_idx >= 0) & (round_idx < rounds) & (cycle_t >= 0) & (cycle_t < input_cycle)
    if not np.any(keep2):
        return np.zeros((n_units, n_bins), dtype=np.float32)

    nid = nid[keep2]
    cycle_t = cycle_t[keep2]
    x = nid // grid_size
    y = nid % grid_size
    px = np.minimum(x // pool_size, pool_grid - 1)
    py = np.minimum(y // pool_size, pool_grid - 1)
    unit = px * pool_grid + py
    b = cycle_t // bin_steps

    linear = unit * n_bins + b
    counts = np.bincount(linear, minlength=n_units * n_bins).reshape(n_units, n_bins)
    return counts.astype(np.float32) / float(rounds)


def cache_file_for_group(cache_dir: Path, *, seed: int, model: str, prefix: int, pool_size: int, bin_steps: int, phase_dur: int) -> Path:
    return cache_dir / f"X_Seed{seed}_{model}_prefix{prefix}_pool{pool_size}_bin{bin_steps}_phase{phase_dur}.npz"


def load_X_cache(cache_path: Path, expected: Dict) -> Optional[Tuple[np.ndarray, Dict]]:
    if not cache_path.exists():
        return None
    with np.load(cache_path, allow_pickle=False) as d:
        meta = json.loads(str(d["meta_json"]))
        for k, v in expected.items():
            if meta.get(k) != v:
                return None
        X = d["X_counts"].astype(np.float32, copy=False)
    meta["loaded_X_cache"] = True
    return X, meta


def save_X_cache(cache_path: Path, X: np.ndarray, meta: Dict) -> None:
    ensure_dir(cache_path.parent)
    meta_json = json.dumps(meta, sort_keys=True)
    np.savez_compressed(cache_path, X_counts=X.astype(np.float32), meta_json=np.array(meta_json))


def build_X_for_group(
    decoder_dir: Path,
    *,
    prefix: int,
    replay_seeds: Sequence[int],
    pool_size: int,
    bin_steps: int,
    phase_dur: int,
) -> Tuple[np.ndarray, Dict]:
    meta = infer_group_metadata(decoder_dir, prefix, replay_seeds, default_phase_dur=phase_dur)
    X_list = []
    used_seeds = []
    for i, rp in enumerate(replay_seeds, 1):
        spikes_path = decoder_dir / f"Spikes_prefix{prefix}_rp{int(rp)}.bin"
        summary_path = decoder_dir / f"summary_prefix{prefix}_rp{int(rp)}.pt"
        if not spikes_path.exists() or not summary_path.exists():
            print(f"[WARN] missing replay seed {rp}; skipping", flush=True)
            continue
        Xi = sparse_spikes_to_pooled_counts(
            spikes_path,
            grid_size=meta["grid_size"],
            pool_size=pool_size,
            stable_since=meta["stable_since"],
            input_cycle=meta["input_cycle"],
            rounds=meta["rounds"],
            bin_steps=bin_steps,
        )
        X_list.append(Xi)
        used_seeds.append(int(rp))
        if i % max(1, len(replay_seeds) // 5) == 0:
            print(f"    loaded {i}/{len(replay_seeds)} replay files", flush=True)

    if len(X_list) < 4:
        raise RuntimeError(f"Too few replay files loaded: {len(X_list)}")
    X = np.stack(X_list, axis=0)
    meta = dict(meta)
    meta.update({
        "pool_size": int(pool_size),
        "bin_steps": int(bin_steps),
        "phase_dur": int(phase_dur),
        "replay_seeds_used": used_seeds,
        "n_conditions": len(used_seeds),
        "n_units": int(X.shape[1]),
        "n_bins": int(X.shape[2]),
        "loaded_X_cache": False,
    })
    return X, meta


def build_X_for_group_cached(
    decoder_dir: Path,
    *,
    seed: int,
    model: str,
    prefix: int,
    replay_seeds: Sequence[int],
    pool_size: int,
    bin_steps: int,
    phase_dur: int,
    cache_dir: Path,
    use_cache: bool = True,
    overwrite_cache: bool = False,
) -> Tuple[np.ndarray, Dict]:
    expected = {
        "seed": int(seed),
        "model": str(model),
        "prefix": int(prefix),
        "pool_size": int(pool_size),
        "bin_steps": int(bin_steps),
        "phase_dur": int(phase_dur),
        "replay_seeds_used": [int(x) for x in replay_seeds],
    }
    cache_path = cache_file_for_group(cache_dir, seed=seed, model=model, prefix=prefix, pool_size=pool_size, bin_steps=bin_steps, phase_dur=phase_dur)
    if use_cache and not overwrite_cache:
        cached = load_X_cache(cache_path, expected)
        if cached is not None:
            X, meta = cached
            print(f"[X CACHE] loaded {cache_path}", flush=True)
            return X, meta

    X, meta = build_X_for_group(
        decoder_dir,
        prefix=prefix,
        replay_seeds=replay_seeds,
        pool_size=pool_size,
        bin_steps=bin_steps,
        phase_dur=phase_dur,
    )
    meta.update(expected)
    if use_cache:
        save_X_cache(cache_path, X, meta)
        print(f"[X CACHE] saved {cache_path}", flush=True)
    return X, meta


def make_prefix_masks(C: int, T: int, *, prefix: int, input_cycle: int, phase_dur: int, bin_steps: int, n_segments: int = 5):
    if input_cycle % phase_dur != 0:
        raise ValueError(f"input_cycle={input_cycle} not divisible by phase_dur={phase_dur}")
    n_positions = input_cycle // phase_dur
    bin_centers = (np.arange(T) + 0.5) * bin_steps
    position_idx = np.floor(bin_centers / phase_dur).astype(int)
    position_idx = np.clip(position_idx, 0, n_positions - 1)
    seg_size = n_positions / float(n_segments)
    seg1 = np.clip(np.floor(position_idx / seg_size).astype(int), 0, n_segments - 1) + 1
    vis_1d = seg1 <= int(prefix)
    occ_1d = seg1 > int(prefix)
    return (
        np.broadcast_to(vis_1d[None, :], (C, T)).copy(),
        np.broadcast_to(occ_1d[None, :], (C, T)).copy(),
        {
            "n_positions": int(n_positions),
            "n_segments": int(n_segments),
            "segment_bin_counts": [int(np.sum(seg1 == s)) for s in range(1, n_segments + 1)],
            "visible_bins": int(np.sum(vis_1d)),
            "occluded_bins": int(np.sum(occ_1d)),
        },
    )


def zscore_by_unit(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mu = np.nanmean(X, axis=(0, 2), keepdims=True)
    sd = np.nanstd(X, axis=(0, 2), keepdims=True)
    return (X - mu) / (sd + eps)


def bh_fdr(pvals: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    pvals = np.asarray(pvals)
    finite = np.isfinite(pvals)
    selected = np.zeros_like(pvals, dtype=bool)
    p = pvals[finite]
    if p.size == 0:
        return selected
    order = np.argsort(p)
    ps = p[order]
    thresh = alpha * (np.arange(1, len(ps) + 1) / len(ps))
    ok = ps <= thresh
    if np.any(ok):
        selected[finite] = pvals[finite] <= ps[np.max(np.where(ok)[0])]
    return selected


def compute_peak_info(X: np.ndarray, mask: np.ndarray, *, smooth_sigma=0.0, edge_exclude_bins=0, min_peak_count=0.02):
    C, N, _ = X.shape
    peak_tau = np.full((C, N), np.nan, dtype=np.float32)
    peak_idx_rel = np.full((C, N), np.nan, dtype=np.float32)
    phase_lengths = np.zeros(C, dtype=int)
    for c in range(C):
        idx = np.where(mask[c])[0]
        if len(idx) < 2:
            continue
        phase = X[c][:, idx].astype(np.float32, copy=False)
        if smooth_sigma and smooth_sigma > 0:
            phase = gaussian_filter1d(phase, sigma=float(smooth_sigma), axis=1, mode="nearest")
        L = phase.shape[1]
        phase_lengths[c] = L
        e = int(edge_exclude_bins)
        if L <= 2 * e + 1:
            continue
        search = phase[:, e:L - e] if e > 0 else phase
        row_max = np.nanmax(search, axis=1)
        valid = np.isfinite(row_max) & (row_max >= float(min_peak_count))
        if not np.any(valid):
            continue
        valid_units = np.where(valid)[0]
        arg_full = np.nanargmax(search[valid_units], axis=1) + e
        peak_idx_rel[c, valid_units] = arg_full
        peak_tau[c, valid_units] = arg_full / max(1, L - 1)
    return peak_tau, peak_idx_rel, phase_lengths


def peak_tau_to_condition_ranks(peak_tau: np.ndarray) -> np.ndarray:
    C, N = peak_tau.shape
    ranks = np.full((C, N), np.nan, dtype=np.float32)
    for c in range(C):
        ok = np.isfinite(peak_tau[c])
        units = np.where(ok)[0]
        if len(units) < 2:
            continue
        order = units[np.argsort(peak_tau[c, units])]
        ranks[c, order] = np.linspace(0, 1, len(order), dtype=np.float32)
    return ranks


def select_fdr_stable_candidates(ranks: np.ndarray, *, alpha=0.05, n_perm=1000, min_valid_frac=0.8, use_fdr=True, seed=0) -> Dict:
    rng = np.random.default_rng(seed)
    _, N = ranks.shape
    valid_frac = np.mean(np.isfinite(ranks), axis=0)
    eligible = valid_frac >= min_valid_frac
    obs_std = np.nanstd(ranks, axis=0)
    mean_rank = np.nanmean(ranks, axis=0)
    null_leq_count = np.zeros(N, dtype=np.int64)
    for _ in range(int(n_perm)):
        shuffled = np.full_like(ranks, np.nan)
        for c in range(ranks.shape[0]):
            ok = np.isfinite(ranks[c])
            units = np.where(ok)[0]
            if len(units) > 1:
                vals = ranks[c, units]
                shuffled[c, units] = vals[rng.permutation(len(vals))]
        null_std = np.nanstd(shuffled, axis=0)
        null_leq_count += null_std <= obs_std
    pvals = (null_leq_count + 1) / (int(n_perm) + 1)
    pvals[~eligible] = np.nan
    pvals[~np.isfinite(obs_std)] = np.nan
    candidate_mask = bh_fdr(pvals, alpha=alpha) if use_fdr else (np.isfinite(pvals) & (pvals < alpha))
    candidates = np.where(candidate_mask)[0]
    candidates = candidates[np.argsort(obs_std[candidates])]
    return {
        "candidates": candidates.astype(int),
        "mean_rank": mean_rank,
        "obs_std": obs_std,
        "stability_index": 1.0 - obs_std,
        "valid_frac": valid_frac,
        "pvals": pvals,
        "candidate_mask": candidate_mask,
        "eligible": eligible,
    }


def kendall_tau_x_order_y_fast(y: np.ndarray) -> float:
    y = np.asarray(y)
    y = y[np.isfinite(y)]
    m = len(y)
    if m < 3:
        return np.nan
    _, inv, counts = np.unique(y, return_inverse=True, return_counts=True)
    n_unique = len(counts)
    bit = np.zeros(n_unique + 1, dtype=np.int64)

    def bit_add(i, v):
        i += 1
        while i <= n_unique:
            bit[i] += v
            i += i & -i

    def bit_sum(i):
        i += 1
        s = 0
        while i > 0:
            s += bit[i]
            i -= i & -i
        return s

    discord = 0
    seen = 0
    for r in inv:
        discord += seen - bit_sum(r)
        bit_add(r, 1)
        seen += 1
    total = m * (m - 1) / 2
    tie_y = np.sum(counts * (counts - 1) / 2)
    comparable = total - tie_y
    if comparable <= 0:
        return np.nan
    return float((comparable - 2 * discord) / np.sqrt(total * comparable))


def mean_condition_kendall_fast(peak_tau: np.ndarray, order: np.ndarray) -> float:
    vals = [kendall_tau_x_order_y_fast(peak_tau[c, order]) for c in range(peak_tau.shape[0])]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else np.nan


def condition_kendall_scores(peak_tau: np.ndarray, order: np.ndarray) -> np.ndarray:
    return np.array([kendall_tau_x_order_y_fast(peak_tau[c, order]) for c in range(peak_tau.shape[0])], dtype=np.float32)


def order_from_train_ranks(ranks_train: np.ndarray, units: np.ndarray) -> np.ndarray:
    mean_rank = np.nanmean(ranks_train[:, units], axis=0)
    ok = np.isfinite(mean_rank)
    units_ok = units[ok]
    return units_ok[np.argsort(mean_rank[ok])]


def make_k_grid(n_candidates: int, *, k_min: int, k_step: int, max_k: int) -> np.ndarray:
    if n_candidates <= 0:
        return np.array([], dtype=int)
    hi = int(min(n_candidates, max_k))
    if hi < k_min:
        return np.array([hi], dtype=int)
    ks = list(range(int(k_min), hi + 1, int(k_step)))
    if hi not in ks:
        ks.append(hi)
    return np.array(sorted(set(ks)), dtype=int)


def cv_k_curve(ranks: np.ndarray, peak_tau: np.ndarray, candidates: np.ndarray, k_grid: np.ndarray, *, n_splits=100, seed=0):
    rng = np.random.default_rng(seed)
    C, _ = ranks.shape
    tau_mat = np.full((int(n_splits), len(k_grid)), np.nan, dtype=np.float32)
    candidates = np.asarray(candidates, dtype=int)
    for s in range(int(n_splits)):
        perm = rng.permutation(C)
        train_idx = perm[: C // 2]
        test_idx = perm[C // 2:]
        train_ranks = ranks[train_idx]
        train_std = np.nanstd(train_ranks[:, candidates], axis=0)
        ok = np.isfinite(train_std)
        cand_sorted = candidates[ok][np.argsort(train_std[ok])]
        for i, K in enumerate(k_grid):
            if len(cand_sorted) < K:
                continue
            train_order = order_from_train_ranks(train_ranks, cand_sorted[:K])
            if len(train_order) >= 5:
                tau_mat[s, i] = mean_condition_kendall_fast(peak_tau[test_idx], train_order)
    mean_tau = np.nanmean(tau_mat, axis=0)
    denom = np.sqrt(np.maximum(1, np.sum(np.isfinite(tau_mat), axis=0)))
    sem_tau = np.nanstd(tau_mat, axis=0, ddof=1) / denom
    return tau_mat, mean_tau, sem_tau


def choose_k_by_tau_threshold(k_grid: np.ndarray, mean_tau: np.ndarray, *, tau_threshold: float) -> Tuple[int, int, float, bool]:
    if len(k_grid) == 0 or np.all(~np.isfinite(mean_tau)):
        return 0, 0, np.nan, False
    valid = np.isfinite(mean_tau)
    k_valid = k_grid[valid]
    tau_valid = mean_tau[valid]
    best_idx = int(np.nanargmax(tau_valid))
    k_best = int(k_valid[best_idx])
    passing = tau_valid >= float(tau_threshold)
    if np.any(passing):
        # user-requested policy: largest K satisfying threshold
        idx = np.where(passing)[0][-1]
        return int(k_valid[idx]), k_best, float(tau_valid[idx]), True
    return k_best, k_best, float(tau_valid[best_idx]), False


def final_order_from_full_data(ranks: np.ndarray, candidates: np.ndarray, *, k_selected: int) -> Tuple[np.ndarray, int]:
    candidates = np.asarray(candidates, dtype=int)
    if len(candidates) == 0 or k_selected <= 0:
        return np.array([], dtype=int), 0
    K = int(min(k_selected, len(candidates)))
    full_std = np.nanstd(ranks[:, candidates], axis=0)
    ok = np.isfinite(full_std)
    cand_sorted = candidates[ok][np.argsort(full_std[ok])]
    selected = cand_sorted[:K]
    mean_rank = np.nanmean(ranks[:, selected], axis=0)
    return selected[np.argsort(mean_rank)].astype(int), int(K)


def shuffle_pvalue_order(peak_tau: np.ndarray, order: np.ndarray, observed_mean: float, *, n_shuffle=1000, seed=0):
    rng = np.random.default_rng(seed)
    null = np.full(int(n_shuffle), np.nan, dtype=np.float32)
    for s in range(int(n_shuffle)):
        null[s] = np.nanmean(condition_kendall_scores(peak_tau, rng.permutation(order)))
    p = (np.sum(null >= observed_mean) + 1) / (np.sum(np.isfinite(null)) + 1)
    return float(p), null


def compare_orders(order_a: np.ndarray, order_b: np.ndarray, n_units: int):
    ra = np.full(n_units, np.nan, dtype=np.float32)
    rb = np.full(n_units, np.nan, dtype=np.float32)
    ra[order_a] = np.arange(len(order_a), dtype=np.float32)
    rb[order_b] = np.arange(len(order_b), dtype=np.float32)
    common = np.isfinite(ra) & np.isfinite(rb)
    common_units = np.where(common)[0]
    if len(common_units) < 3:
        return np.nan, common_units.astype(int)
    return float(kendalltau(ra[common], rb[common]).statistic), common_units.astype(int)


def split_half_fixed_unit_order_similarity(ranks: np.ndarray, fixed_units: np.ndarray, *, n_splits=100, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    C, N = ranks.shape
    fixed_units = np.asarray(fixed_units, dtype=int)
    taus = []
    for _ in range(int(n_splits)):
        perm = rng.permutation(C)
        a = perm[: C // 2]
        b = perm[C // 2:]
        tau, _ = compare_orders(order_from_train_ranks(ranks[a], fixed_units), order_from_train_ranks(ranks[b], fixed_units), N)
        if np.isfinite(tau):
            taus.append(tau)
    return np.asarray(taus, dtype=np.float32)


def analyze_phase(
    X_counts: np.ndarray,
    mask: np.ndarray,
    *,
    phase_name: str,
    alpha: float,
    n_perm: int,
    min_valid_frac: float,
    use_fdr: bool,
    smooth_sigma: float,
    edge_exclude_bins: int,
    min_peak_count: float,
    k_min: int,
    k_step: int,
    max_k: int,
    tau_threshold: float,
    n_splits: int,
    n_shuffle: int,
    seed: int,
) -> Dict:
    print(f"  [{phase_name}] computing peaks", flush=True)
    peak_tau, peak_idx_rel, phase_lengths = compute_peak_info(
        X_counts, mask, smooth_sigma=smooth_sigma, edge_exclude_bins=edge_exclude_bins, min_peak_count=min_peak_count
    )
    ranks = peak_tau_to_condition_ranks(peak_tau)

    print(f"  [{phase_name}] selecting stable candidates", flush=True)
    cand_info = select_fdr_stable_candidates(ranks, alpha=alpha, n_perm=n_perm, min_valid_frac=min_valid_frac, use_fdr=use_fdr, seed=seed)
    candidates = cand_info["candidates"]
    print(f"  [{phase_name}] candidates={len(candidates)}", flush=True)
    if len(candidates) < 5:
        return {
            "ok": False,
            "reason": f"too few candidates: {len(candidates)}",
            "peak_tau": peak_tau,
            "peak_idx_rel": peak_idx_rel,
            "phase_lengths": phase_lengths,
            "ranks": ranks,
            "candidate_info": cand_info,
            "candidates": candidates,
            "order": np.array([], dtype=int),
        }

    k_grid = make_k_grid(len(candidates), k_min=k_min, k_step=k_step, max_k=max_k)
    tau_mat, mean_tau, sem_tau = cv_k_curve(ranks, peak_tau, candidates, k_grid, n_splits=n_splits, seed=seed + 11)
    k_selected, k_best, selected_cv_tau, passed = choose_k_by_tau_threshold(k_grid, mean_tau, tau_threshold=tau_threshold)
    order, k_actual = final_order_from_full_data(ranks, candidates, k_selected=k_selected)
    scores = condition_kendall_scores(peak_tau, order) if len(order) else np.array([], dtype=np.float32)
    observed_mean = float(np.nanmean(scores)) if scores.size else np.nan
    p_order, null_order = shuffle_pvalue_order(peak_tau, order, observed_mean, n_shuffle=n_shuffle, seed=seed + 23) if len(order) else (np.nan, np.array([]))
    split_taus = split_half_fixed_unit_order_similarity(ranks, order, n_splits=n_splits, seed=seed + 37) if len(order) else np.array([])
    return {
        "ok": True,
        "peak_tau": peak_tau,
        "peak_idx_rel": peak_idx_rel,
        "phase_lengths": phase_lengths,
        "ranks": ranks,
        "candidate_info": cand_info,
        "candidates": candidates,
        "k_grid": k_grid,
        "tau_mat": tau_mat,
        "mean_tau": mean_tau,
        "sem_tau": sem_tau,
        "k_best": int(k_best),
        "k_selected": int(k_actual),
        "selected_cv_tau": float(selected_cv_tau),
        "tau_threshold": float(tau_threshold),
        "passed_tau_threshold": bool(passed),
        "max_k": int(max_k),
        "order": order,
        "scores": scores,
        "mean_score": observed_mean,
        "p_order": p_order,
        "null_order": null_order,
        "split_taus": split_taus,
        "split_tau_median": float(np.nanmedian(split_taus)) if split_taus.size else np.nan,
    }


def plot_peak_order_panel(ax, peak_tau, order, title, subtitle):
    if len(order) == 0:
        ax.text(0.5, 0.5, "no order", ha="center", va="center")
        ax.set_axis_off()
        return
    raw = peak_tau[:, order]
    mean_t = np.nanmean(raw, axis=0)
    for i in range(len(order)):
        vals = raw[:, i]
        ok = np.isfinite(vals)
        if np.any(ok):
            ax.scatter(vals[ok], np.full(np.sum(ok), i), s=6, c="0.6", alpha=0.25, linewidths=0, rasterized=True)
    ax.scatter(mean_t, np.arange(len(order)), s=10, c="k", alpha=0.9, linewidths=0)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(len(order), -1)
    ax.set_xlabel("normalized peak time")
    ax.set_ylabel("pooled units")
    ax.set_title(title + "\n" + subtitle, fontsize=10)


def _phase_subtitle(phase: Dict) -> str:
    scores = phase.get("scores", np.array([np.nan]))
    return (
        f"K={phase.get('k_selected', 0)}, heldout tau={phase.get('selected_cv_tau', np.nan):.4f}\n"
        f"split-half tau={phase.get('split_tau_median', np.nan):.4f}\n"
        f"mean tau={np.nanmean(scores):.4f}, threshold={phase.get('tau_threshold', np.nan):.2f}"
    )


def plot_main_figure(*, vis, occ, order_tau_vo, common_units, out_png: Path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    plot_peak_order_panel(
        axes[0], vis["peak_tau"], vis["order"],
        "Visible selected units\n(in visible sorted order)",
        _phase_subtitle(vis),
    )
    plot_peak_order_panel(
        axes[1], occ["peak_tau"], occ["order"],
        "Occluded selected units\n(in occluded sorted order)",
        _phase_subtitle(occ),
    )
    common_set = set(common_units.tolist())
    common_in_occ_order = np.array([u for u in occ["order"] if u in common_set], dtype=int)
    plot_peak_order_panel(
        axes[2], vis["peak_tau"], common_in_occ_order,
        "Visible selected/common units\n(in occluded sorted order)",
        f"visible-occ order tau={order_tau_vo:.4f}\ncommon units={len(common_in_occ_order)}",
    )
    plt.tight_layout()
    fig.savefig(out_png, dpi=250)
    plt.close(fig)


def plot_k_curve(phase: Dict, *, out_png: Path, title: str):
    k_grid = phase.get("k_grid", np.array([]))
    if len(k_grid) == 0:
        return
    mean_tau = phase["mean_tau"]
    sem_tau = phase["sem_tau"]
    plt.figure(figsize=(6.2, 4.2))
    plt.plot(k_grid, mean_tau, marker="o", lw=1.5, label="held-out tau")
    plt.fill_between(k_grid, mean_tau - sem_tau, mean_tau + sem_tau, alpha=0.2)
    plt.axhline(phase["tau_threshold"], ls="--", lw=1.2, color="0.2", label=f"threshold={phase['tau_threshold']:.2f}")
    plt.axvline(phase["k_selected"], ls="-", lw=1.6, color="k", label=f"selected K={phase['k_selected']}")
    plt.axvline(phase["k_best"], ls=":", lw=1.2, color="0.4", label=f"best K={phase['k_best']}")
    plt.xlabel("K: number of candidate units included")
    plt.ylabel("held-out mean Kendall tau")
    plt.title(title + f"; max_k={phase.get('max_k', np.nan)}")
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=220)
    plt.close()



# End of analysis utilities used by the final three-condition pipeline.
