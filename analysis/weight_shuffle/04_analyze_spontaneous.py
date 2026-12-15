#!/usr/bin/env python3
"""Compare spontaneous--evoked alignment and ordered replay in intact vs shuffled networks."""
from __future__ import annotations

from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import kendalltau

from control_analysis_utils import (
    SPIKE_DTYPE,
    bootstrap_median,
    load_cfg,
    load_trial_average,
    paired_signflip,
    parse_ints,
)


def condition_paths(root: Path, seed: int, condition: str):
    d = root / f'Seed{seed}' / condition
    return {
        'tracks_summary': d / 'summary_tracks.pt',
        'tracks_spikes': d / 'Spikes_tracks.bin',
        'none_summary': d / 'summary_none.pt',
        'none_spikes': d / 'Spikes_none.bin',
    }


def gaussian_torch(x, sigma_steps: float):
    import torch
    import torch.nn.functional as F
    if sigma_steps <= 0:
        return x
    radius = int(4 * sigma_steps + 0.5)
    grid = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (grid / sigma_steps) ** 2)
    kernel /= kernel.sum()
    kernel = kernel.view(1, 1, -1).repeat(x.shape[0], 1, 1)
    z = F.pad(x.unsqueeze(0), (radius, radius), mode='reflect')
    return F.conv1d(z, kernel, groups=x.shape[0]).squeeze(0)


def fv_one(paths: Dict[str, Path], *, sigma_ms: float, dt_ms: float, k: int, device: str, seed: int):
    import torch
    ev, _ = load_trial_average(paths['tracks_summary'], paths['tracks_spikes'])
    sp, _ = load_trial_average(paths['none_summary'], paths['none_spikes'])
    dev = torch.device(device if device.startswith('cuda') and torch.cuda.is_available() else 'cpu')
    if dev.type == 'cuda':
        torch.cuda.set_device(dev)
    ev_t = torch.from_numpy(ev).to(dev)
    sp_t = torch.from_numpy(sp).to(dev)
    sigma = sigma_ms / dt_ms
    ev_t = gaussian_torch(ev_t, sigma)
    sp_t = gaussian_torch(sp_t, sigma)
    ev_t -= ev_t.mean(dim=1, keepdim=True)
    sp_t -= sp_t.mean(dim=1, keepdim=True)
    kk = min(k, ev_t.shape[0], ev_t.shape[1])
    torch.manual_seed(seed)
    u_ev, _, _ = torch.svd_lowrank(ev_t, q=min(kk + 8, min(ev_t.shape)))
    torch.manual_seed(seed + 1)
    _, s_sp, _ = torch.svd_lowrank(sp_t, q=min(kk + 8, min(sp_t.shape)))
    basis = u_ev[:, :kk]
    numerator = torch.sum((basis.T @ sp_t) ** 2)
    denominator = torch.sum(s_sp[:kk] ** 2).clamp_min(1e-12)
    value = float((numerator / denominator).item())
    del ev_t, sp_t, ev, sp
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    return value


def load_pooled_trials(summary: Path, spikes: Path, *, pool: int, bin_steps: int):
    cfg = load_cfg(summary)
    stable = int(cfg.get('stable_since', 1500))
    cycle = int(cfg['input_cycle'])
    steps = int(cfg['steps'])
    grid = int(cfg.get('grid_size', 250))
    trials = (steps - stable) // cycle
    if cycle % bin_steps:
        raise ValueError('cycle/bin mismatch')
    pg = int(np.ceil(grid / pool))
    units = pg * pg
    bins = cycle // bin_steps
    out = np.zeros((trials, units, bins), dtype=np.float32)
    rec = np.fromfile(spikes, dtype=SPIKE_DTYPE)
    if len(rec):
        s = rec['step'].astype(np.int64, copy=False)
        nid = rec['neuron_id'].astype(np.int64, copy=False)
        rel = s - stable
        keep = (rel >= 0) & (rel < trials * cycle) & (nid < grid * grid)
        rel = rel[keep]
        nid = nid[keep]
        trial = rel // cycle
        t = (rel % cycle) // bin_steps
        row = nid // grid
        col = nid % grid
        unit = np.minimum(row // pool, pg - 1) * pg + np.minimum(col // pool, pg - 1)
        lin = (trial * units + unit) * bins + t
        out = np.bincount(lin, minlength=trials * units * bins).reshape(trials, units, bins).astype(np.float32)
    return out, cfg


def bh(p):
    p = np.asarray(p, dtype=float)
    if len(p) == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * len(p) / np.arange(1, len(p) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty_like(adj)
    out[order] = np.minimum(adj, 1.0)
    return out


def segments(mask):
    q = np.pad(mask.astype(np.int8), (1, 1))
    d = np.diff(q)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def replay_one(paths: Dict[str, Path], *, pool: int, bin_ms: float, dt_ms: float, smooth_ms: float,
               top_k: int, tolerance_ms: float, percentile: float, n_shuffle: int, alpha: float, seed: int):
    bin_steps = max(1, int(round(bin_ms / dt_ms)))
    ev, _ = load_pooled_trials(paths['tracks_summary'], paths['tracks_spikes'], pool=pool, bin_steps=bin_steps)
    sp, sp_cfg = load_pooled_trials(paths['none_summary'], paths['none_spikes'], pool=pool, bin_steps=bin_steps)
    sigma = smooth_ms / (bin_steps * dt_ms)
    evs = gaussian_filter1d(ev, sigma=sigma, axis=2, mode='reflect')
    a, b = evs[::2].mean(0), evs[1::2].mean(0)
    allm = evs.mean(0)
    pa, pb, pall = np.argmax(a, 1), np.argmax(b, 1), np.argmax(allm, 1)
    strength = np.minimum(np.max(a, 1), np.max(b, 1))
    tol = max(1, int(round(tolerance_ms / (bin_steps * dt_ms))))
    reliable = (np.abs(pa - pb) <= tol) & (pall > 0) & (pall < allm.shape[1] - 1)
    cand = np.flatnonzero(reliable)
    if len(cand) < min(25, top_k):
        cand = np.arange(allm.shape[0])
    chosen = cand[np.argsort(strength[cand])[-min(top_k, len(cand)):]]
    chosen = chosen[np.argsort(pall[chosen], kind='stable')]

    rng = np.random.default_rng(seed)
    event_rows = []
    total_sec = sp.shape[0] * sp.shape[2] * bin_steps * dt_ms / 1000.0
    for trial in range(sp.shape[0]):
        raw = sp[trial]
        sm = gaussian_filter1d(raw, sigma=sigma, axis=1, mode='reflect')
        pop = sm.sum(0)
        threshold = np.percentile(pop, percentile)
        mask = pop >= threshold
        merged = []
        for st, en in segments(mask):
            if merged and st - merged[-1][1] <= max(0, int(round(3.0 / (bin_steps * dt_ms)))):
                merged[-1][1] = en
            else:
                merged.append([int(st), int(en)])
        for st, en in merged:
            pad = max(0, int(round(5.0 / (bin_steps * dt_ms))))
            st = max(0, st - pad)
            en = min(sm.shape[1], en + pad)
            dur_ms = (en - st) * bin_steps * dt_ms
            if dur_ms < 8.0:
                continue
            if dur_ms > 100.0:
                peak = st + int(np.argmax(pop[st:en]))
                half = max(1, int(round(50.0 / (bin_steps * dt_ms))))
                st = max(0, peak - half)
                en = min(sm.shape[1], st + 2 * half)
            rr = raw[chosen, st:en]
            active = rr.sum(1) > 0
            if np.mean(active) < 0.25 or np.sum(active) < 5:
                continue
            peaks = np.argmax(sm[chosen, st:en], 1)
            rank = np.arange(len(chosen), dtype=float)
            tau = kendalltau(rank[active], peaks[active], variant='b').statistic
            if not np.isfinite(tau):
                continue
            null = np.empty(n_shuffle)
            for j in range(n_shuffle):
                null[j] = kendalltau(rng.permutation(rank[active]), peaks[active], variant='b').statistic
            null = np.nan_to_num(null)
            p = (1 + np.sum(null >= tau)) / (n_shuffle + 1)
            event_rows.append([tau, p])
    if event_rows:
        arr = np.asarray(event_rows, dtype=float)
        q = bh(arr[:, 1])
        ordered = (arr[:, 0] > 0) & (q < alpha)
        rate = float(np.sum(ordered) / max(total_sec, 1e-12))
        fraction = float(np.mean(ordered))
        n_events = int(len(arr))
    else:
        rate, fraction, n_events = 0.0, 0.0, 0
    return {'ordered_event_rate_hz': rate, 'ordered_event_fraction': fraction, 'n_candidate_events': n_events}


def analyze_seed(seed: int, condition: str, args) -> Dict:
    paths = condition_paths(Path(args.results_root), seed, condition)
    if not all(p.exists() for p in paths.values()):
        raise FileNotFoundError(f'missing tracks/none for Seed{seed} {condition}')
    fv = fv_one(paths, sigma_ms=args.fv_sigma_ms, dt_ms=args.dt_ms, k=args.fv_k,
                device=args.device, seed=args.analysis_seed + seed)
    replay = replay_one(paths, pool=args.pool_size, bin_ms=args.bin_ms, dt_ms=args.dt_ms,
                        smooth_ms=args.replay_smooth_ms, top_k=args.top_k,
                        tolerance_ms=args.peak_tolerance_ms, percentile=args.event_percentile,
                        n_shuffle=args.n_order_shuffles, alpha=args.alpha,
                        seed=args.analysis_seed + seed * 1009)
    return {'training_seed': seed, 'condition': condition, 'fv': fv, **replay}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-root', default=str(Path(__file__).resolve().parents[2] / "results"))
    p.add_argument('--outdir', default=str(Path(__file__).resolve().parents[2] / "results/shuffle_control"))
    p.add_argument('--seeds', default='0-49')
    p.add_argument('--conditions', default='Trajectory_trained,Trajectory_shuffled')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--dt-ms', type=float, default=0.1)
    p.add_argument('--fv-sigma-ms', type=float, default=5.0)
    p.add_argument('--fv-k', type=int, default=10)
    p.add_argument('--pool-size', type=int, default=5)
    p.add_argument('--bin-ms', type=float, default=1.0)
    p.add_argument('--replay-smooth-ms', type=float, default=2.0)
    p.add_argument('--top-k', type=int, default=150)
    p.add_argument('--peak-tolerance-ms', type=float, default=8.0)
    p.add_argument('--event-percentile', type=float, default=85.0)
    p.add_argument('--n-order-shuffles', type=int, default=500)
    p.add_argument('--alpha', type=float, default=0.05)
    p.add_argument('--analysis-seed', type=int, default=20260719)
    args = p.parse_args()

    conditions = [x.strip() for x in args.conditions.split(',') if x.strip()]
    rows = []
    # GPU FV is safest serially. CPU/process parallel can be enabled explicitly.
    if args.workers <= 1:
        for seed in parse_ints(args.seeds):
            for condition in conditions:
                try:
                    row = analyze_seed(seed, condition, args)
                    rows.append(row)
                    print(f"[DONE] Seed{seed} {condition}: FV={row['fv']:.3f}, replay={row['ordered_event_rate_hz']:.3f}")
                except FileNotFoundError as e:
                    print(f'[WARN] {e}')
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(analyze_seed, s, c, args): (s, c) for s in parse_ints(args.seeds) for c in conditions}
            for fut in as_completed(futs):
                rows.append(fut.result())
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'shuffle_spontaneous_metrics.csv', index=False)
    stats = []
    for metric in ['fv', 'ordered_event_rate_hz', 'ordered_event_fraction']:
        pivot = df.pivot(index='training_seed', columns='condition', values=metric)
        if not all(c in pivot.columns for c in conditions):
            continue
        paired = pivot[conditions].dropna()
        diff = paired[conditions[0]].to_numpy() - paired[conditions[1]].to_numpy()
        med, lo, hi = bootstrap_median(diff, seed=700 + len(stats))
        stats.append({'metric': metric, 'n': len(diff), 'condition_a': conditions[0], 'condition_b': conditions[1],
                      'median_a_minus_b': med, 'ci_low': lo, 'ci_high': hi,
                      'p_signflip_greater': paired_signflip(diff, seed=900 + len(stats))})
    pd.DataFrame(stats).to_csv(out / 'shuffle_spontaneous_stats.csv', index=False)
    print(f'[DONE] {out}')


if __name__ == '__main__':
    main()
