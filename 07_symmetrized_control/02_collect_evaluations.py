#!/usr/bin/env python3
"""Reuse the weight-shuffle replay collector for both reciprocal interventions."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--main-py", default=None)
    p.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2]),
                   help="Directory containing Seed*/")
    p.add_argument("--seeds", default="0-19")
    p.add_argument("--replay-seeds", default="10000")
    p.add_argument("--prefixes", default="2")
    p.add_argument("--gpu-ids", default="0,1,2,3,4,5")
    p.add_argument("--tasks-per-gpu", type=int, default=2)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    package_parent = Path(__file__).resolve().parents[1]
    collector = package_parent / "06_weight_shuffle" / "02_collect_shuffle_evaluations.py"
    if not collector.exists():
        collector = Path(__file__).resolve().parents[2] / "codes" / "06_weight_shuffle" / "02_collect_shuffle_evaluations.py"
    main_py = args.main_py or str(collector.parents[1] / "main.py")
    for condition in ("Trajectory_symmetrized", "Trajectory_reversed"):
        cmd = [args.python, str(collector), "--python", args.python, "--main-py", main_py,
               "--results-root", args.results_root, "--seeds", args.seeds,
               "--condition", condition, "--replay-seeds", args.replay_seeds,
               "--prefixes", args.prefixes, "--gpu-ids", args.gpu_ids,
               "--tasks-per-gpu", str(args.tasks_per_gpu),
               "--log-dir", str(Path(args.results_root) / "symmetrized_control" / "logs" / condition)]
        if args.overwrite:
            cmd.append("--overwrite")
        if args.dry_run:
            cmd.append("--dry-run")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
