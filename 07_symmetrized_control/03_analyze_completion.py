#!/usr/bin/env python3
"""Reuse the established completion analysis for intact-vs-intervention contrasts."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--python", default=sys.executable)
    default_root = Path(__file__).resolve().parents[2]
    p.add_argument("--results-root", default=str(default_root))
    p.add_argument("--outdir", default=str(default_root / "symmetrized_control"))
    p.add_argument("--seeds", default="0-19")
    p.add_argument("--replay-seeds", default="10000")
    p.add_argument("--prefixes", default="2")
    args = p.parse_args()
    analyzer = Path(__file__).resolve().parents[1] / "06_weight_shuffle" / "03_analyze_completion.py"
    if not analyzer.exists():
        analyzer = Path(__file__).resolve().parents[2] / "codes" / "06_weight_shuffle" / "03_analyze_completion.py"
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    combined = []
    stats = []
    for condition in ("Trajectory_symmetrized", "Trajectory_reversed"):
        pair_out = out / condition
        cmd = [args.python, str(analyzer), "--results-root", args.results_root,
               "--outdir", str(pair_out), "--seeds", args.seeds,
               "--conditions", f"Trajectory_trained,{condition}",
               "--replay-seeds", args.replay_seeds, "--prefixes", args.prefixes]
        subprocess.run(cmd, check=True)
        combined.append(pd.read_csv(pair_out / "shuffle_completion_by_seed.csv"))
        s = pd.read_csv(pair_out / "shuffle_completion_stats.csv")
        s["intervention"] = condition
        stats.append(s)
    pd.concat(combined, ignore_index=True).drop_duplicates(
        ["training_seed", "condition"]).to_csv(out / "completion_by_seed.csv", index=False)
    pd.concat(stats, ignore_index=True).to_csv(out / "completion_pairwise_stats.csv", index=False)
    print(f"[DONE] {out}")


if __name__ == "__main__":
    main()
