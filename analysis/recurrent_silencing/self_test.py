#!/usr/bin/env python3
from __future__ import annotations

import numpy as np

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("analysis", HERE / "05_analyze_silencing_completion.py")
analysis = module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(analysis)


def synthetic_activity(reverse: bool = False):
    grid = 250
    pool = 5
    pg = grid // pool
    n_positions = 66
    activity = np.zeros((pg * pg, n_positions), dtype=np.float32)
    coords = analysis.unit_centers(grid, pool)
    positions = np.arange(n_positions - 1, -1, -1) if reverse else np.arange(n_positions)
    for t, p in enumerate(positions):
        center = np.array([25.0 + 3.0 * p, 25.0 + 3.0 * p])
        d = analysis.torus_delta(coords, center, grid)
        activity[np.linalg.norm(d, axis=1) <= 8.0, t] = 5.0
    cfg = {"grid_size": grid, "input_cycle": n_positions * 20}
    return activity, cfg


def main():
    forward, cfg = synthetic_activity(False)
    reverse, _ = synthetic_activity(True)
    f = analysis.fixed_trajectory_metrics(forward, cfg, 2, pool=5, bin_steps=20, path_radius=8.0, off_shift=35.0)
    r = analysis.fixed_trajectory_metrics(reverse, cfg, 2, pool=5, bin_steps=20, path_radius=8.0, off_shift=35.0)
    assert f["cue_off_position_tracking_tau"] > 0.8, f
    assert f["cue_off_forward_minus_reverse"] > 0, f
    assert r["cue_off_position_tracking_tau"] < -0.8, r
    assert r["cue_off_forward_minus_reverse"] < f["cue_off_forward_minus_reverse"], (f, r)
    print("self-test passed")


if __name__ == "__main__":
    main()
