#!/usr/bin/env python3
"""Compare intact and distance-shuffled trajectory-trained circuits during partial-cue completion."""
from __future__ import annotations

from pathlib import Path
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from control_analysis_utils import (
    bootstrap_median,
    load_pooled_replay_average,
    paired_signflip,
    parse_ints,
    prefix_mask_info,
)


def unit_centers(grid: int, pool: int) -> np.ndarray:
    pg = int(np.ceil(grid / pool))
    rows, cols = np.meshgrid(np.arange(pg), np.arange(pg), indexing='ij')
    return np.column_stack([(rows.ravel() + 0.5) * pool, (cols.ravel() + 0.5) * pool])


def torus_delta(x: np.ndarray, center: np.ndarray, grid: int) -> np.ndarray:
    d = x - center[None, :]
    return (d + grid / 2.0) % grid - grid / 2.0


def path_centers(n_positions: int, *, start: float = 25.0, step: float = 3.0) -> np.ndarray:
    p = np.arange(n_positions, dtype=float)
    return np.column_stack([start + step * p, start + step * p])


def metric_one(activity: np.ndarray, cfg: Dict, prefix: int, *, pool: int, bin_steps: int, path_radius: float, off_shift: float):
    grid = int(cfg.get('grid_size', 250))
    vis, hidden, pos_idx, n_positions = prefix_mask_info(cfg, prefix, bin_steps=bin_steps)
    coords = unit_centers(grid, pool)
    centers = path_centers(n_positions)
    train = np.asarray([1.0, 1.0]) / np.sqrt(2.0)
    perp = np.asarray([1.0, -1.0]) / np.sqrt(2.0)

    path_values = []
    off_values = []
    cue_path_values = []
    for t in range(activity.shape[1]):
        center = centers[pos_idx[t]]
        d = torus_delta(coords, center, grid)
        path_mask = np.linalg.norm(d, axis=1) <= path_radius
        off_masks = []
        for sign in (-1.0, 1.0):
            off_center = (center + sign * off_shift * perp) % grid
            off_d = torus_delta(coords, off_center, grid)
            off_masks.append(np.linalg.norm(off_d, axis=1) <= path_radius)
        pv = float(np.mean(activity[path_mask, t])) if np.any(path_mask) else np.nan
        ov = float(np.mean([np.mean(activity[m, t]) for m in off_masks if np.any(m)]))
        if hidden[t]:
            path_values.append(pv)
            off_values.append(ov)
        else:
            cue_path_values.append(pv)

    path_values = np.asarray(path_values, dtype=float)
    off_values = np.asarray(off_values, dtype=float)
    selectivity = float(np.nanmean((path_values - off_values) / (path_values + off_values + 1e-6)))
    path_minus_off = float(np.nanmean(path_values - off_values))
    cue_path = float(np.nanmean(cue_path_values))

    # Sequence direction within a corridor around the hidden trajectory.
    hidden_positions = np.unique(pos_idx[hidden])
    hidden_centers = centers[hidden_positions]
    corridor = np.zeros(len(coords), dtype=bool)
    for center in hidden_centers:
        corridor |= np.linalg.norm(torus_delta(coords, center, grid), axis=1) <= path_radius
    hidden_activity = activity[:, hidden]
    peak_strength = np.nanmax(hidden_activity, axis=1)
    candidate = np.flatnonzero(corridor & np.isfinite(peak_strength) & (peak_strength > 0))
    if len(candidate) > 150:
        candidate = candidate[np.argsort(peak_strength[candidate])[-150:]]
    if len(candidate) >= 5:
        peak_t = np.argmax(hidden_activity[candidate], axis=1)
        projection = coords[candidate] @ train
        direction_tau = float(kendalltau(projection, peak_t, variant='b').statistic)
    else:
        direction_tau = np.nan

    # How far activity's center of mass moves beyond the cue offset along the trained axis.
    proj = coords @ train
    hidden_com = []
    for t in np.flatnonzero(hidden):
        w = np.maximum(activity[:, t], 0.0)
        if np.sum(w) <= 0:
            continue
        hidden_com.append(float(np.sum(w * proj) / np.sum(w)))
    cue_center_proj = float(centers[pos_idx[np.flatnonzero(vis)[-1]]] @ train)
    end_proj = float(centers[-1] @ train)
    reach = (float(np.nanmax(hidden_com)) - cue_center_proj) / max(end_proj - cue_center_proj, 1e-6) if hidden_com else np.nan

    return {
        'cue_path_activity': cue_path,
        'cue_off_path_activity': float(np.nanmean(path_values)),
        'cue_off_offpath_activity': float(np.nanmean(off_values)),
        'cue_off_path_minus_offpath': path_minus_off,
        'cue_off_trajectory_selectivity': selectivity,
        'cue_off_direction_tau': direction_tau,
        'cue_off_completion_reach': float(reach),
    }


def replay_paths(root: Path, seed: int, condition: str, prefix: int, rp: int):
    d = root / f'Seed{seed}' / condition / 'decoder_data'
    suffix = f'_prefix{prefix}_rp{rp}'
    return d / f'summary{suffix}.pt', d / f'Spikes{suffix}.bin'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-root', default=str(Path(__file__).resolve().parents[2] / "results"))
    p.add_argument('--outdir', default=str(Path(__file__).resolve().parents[2] / "results/shuffle_control"))
    p.add_argument('--seeds', default='0-49')
    p.add_argument('--conditions', default='Trajectory_trained,Trajectory_shuffled')
    p.add_argument('--prefixes', default='1,2,3,4')
    p.add_argument('--replay-seeds', default='10000-10019')
    p.add_argument('--pool-size', type=int, default=5)
    p.add_argument('--bin-steps', type=int, default=20)
    p.add_argument('--path-radius', type=float, default=8.0)
    p.add_argument('--off-shift', type=float, default=35.0)
    args = p.parse_args()

    root = Path(args.results_root)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    conditions = [x.strip() for x in args.conditions.split(',') if x.strip()]
    if len(conditions) != 2:
        raise ValueError('exactly two conditions required')
    rows: List[Dict] = []
    for seed in parse_ints(args.seeds):
        for condition in conditions:
            for prefix in parse_ints(args.prefixes):
                replay_metrics = []
                for rp in parse_ints(args.replay_seeds):
                    summary, spikes = replay_paths(root, seed, condition, prefix, rp)
                    if not summary.exists() or not spikes.exists():
                        continue
                    activity, cfg = load_pooled_replay_average(
                        summary, spikes, pool_size=args.pool_size, bin_steps=args.bin_steps
                    )
                    replay_metrics.append(metric_one(
                        activity, cfg, prefix, pool=args.pool_size, bin_steps=args.bin_steps,
                        path_radius=args.path_radius, off_shift=args.off_shift,
                    ))
                if not replay_metrics:
                    print(f'[WARN] no data Seed{seed} {condition} prefix{prefix}', flush=True)
                    continue
                frame = pd.DataFrame(replay_metrics)
                row = {'training_seed': seed, 'condition': condition, 'prefix': prefix, 'n_replays': len(frame)}
                for col in frame.columns:
                    row[col] = float(np.nanmean(frame[col]))
                rows.append(row)
                print(f'[DONE] Seed{seed} {condition} prefix{prefix} n={len(frame)}', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / 'shuffle_completion_by_seed_prefix.csv', index=False)
    seed_df = df.groupby(['training_seed', 'condition'], as_index=False).mean(numeric_only=True)
    seed_df.to_csv(out / 'shuffle_completion_by_seed.csv', index=False)

    stats = []
    for metric in [c for c in seed_df.columns if c.startswith('cue_')]:
        pivot = seed_df.pivot(index='training_seed', columns='condition', values=metric)
        if not all(c in pivot.columns for c in conditions):
            continue
        paired = pivot[conditions].dropna()
        diff = paired[conditions[0]].to_numpy() - paired[conditions[1]].to_numpy()
        med, lo, hi = bootstrap_median(diff, seed=1000 + len(stats))
        pval = paired_signflip(diff, seed=2000 + len(stats), alternative='greater')
        stats.append({
            'metric': metric,
            'condition_a': conditions[0],
            'condition_b': conditions[1],
            'n': len(diff),
            'median_a_minus_b': med,
            'ci_low': lo,
            'ci_high': hi,
            'p_signflip_greater': pval,
        })
    pd.DataFrame(stats).to_csv(out / 'shuffle_completion_stats.csv', index=False)
    print(f'[DONE] {out}')


if __name__ == '__main__':
    main()
