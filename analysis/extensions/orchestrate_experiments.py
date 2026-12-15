#!/usr/bin/env python3
"""Print or run isolated reviewer experiment pipelines.

This manager delegates simulation work to the existing training and partial-cue
collectors.  It never uses the manuscript results root unless explicitly asked.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SPEEDS = {
    "slow": (0.075, 40),
    "baseline": (0.15, 20),
    "fast": (0.30, 10),
}


def code_version(repo: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def command_text(cmd):
    return subprocess.list2cmdline([str(x) for x in cmd])


def execute(cmd, dry_run: bool, expected=None):
    print(("[DRY] " if dry_run else "[RUN] ") + command_text(cmd), flush=True)
    if expected:
        print(f"[OUTPUT] {expected}", flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", choices=["speed", "order_shuffle"])
    p.add_argument("--results-root", required=True, help="New, dedicated output root")
    p.add_argument("--seeds", default="0-49")
    p.add_argument("--gpu-ids", default="0,1,3,4,5,6,7")
    p.add_argument("--prefixes", default="2")
    p.add_argument("--rounds", type=int, default=150)
    p.add_argument("--replay-rounds", type=int, default=10)
    p.add_argument("--tasks-per-gpu", type=int, default=3)
    p.add_argument("--run", action="store_true", help="Execute; default is a safe dry run")
    args = p.parse_args()

    here = Path(__file__).resolve().parent
    repo = here.parents[1]
    root = Path(args.results_root).resolve()
    if root == (repo / "results").resolve():
        raise ValueError("Use a dedicated reviewer result root; refusing manuscript results/")
    root.mkdir(parents=True, exist_ok=True)
    dry = not args.run
    train = repo / "simulation" / "runs" / "00_train.py"
    collect = here.parent / "partial_cue_completion" / "01_collect_partial_cue_replays.py"

    groups = []
    if args.experiment == "speed":
        groups = [(label, "tracks", speed, phase) for label, (speed, phase) in SPEEDS.items()]
    else:
        groups = [
            ("ordered", "tracks", 0.15, 20),
            ("shuffled", "shuffled_tracks", 0.15, 20),
        ]

    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": args.experiment,
        "code_version": code_version(repo),
        "seeds": args.seeds,
        "gpu_ids": args.gpu_ids,
        "rounds": args.rounds,
        "replay_rounds": args.replay_rounds,
        "prefixes": args.prefixes,
        "spatial_path": {"grid": 250, "bounds": [0.1, 0.9], "radius": 6.0,
                         "amplitude": 20.0, "step_lattice_units": 3, "n_positions": 66},
        "exposure_limitation": "150 traversals are fixed; stimulus duration differs with phase duration.",
        "groups": [],
    }

    for label, input_type, speed, phase in groups:
        group_root = root / f"train-{label}"
        input_cycle = 66 * phase
        group_meta = {
            "label": label, "root": str(group_root), "input_type": input_type,
            "speed": speed, "phase_duration": phase, "input_cycle": input_cycle,
            "cumulative_stimulus_steps": input_cycle * args.rounds,
            "conditions": ["Trajectory_trained", "Plasticity_only", "Raw"],
        }
        manifest["groups"].append(group_meta)
        for condition, amplitude, condition_input in (
            ("Trajectory_trained", 20.0, input_type),
            ("Plasticity_only", 0.0, "tracks"),
        ):
            cmd = [sys.executable, str(train), "--seeds", args.seeds, "--root", str(group_root),
                   "--name", condition, "--input-type", condition_input, "--amp", str(amplitude),
                   "--speed", str(speed), "--phase-dur", str(phase), "--rounds", str(args.rounds),
                   "--gpu-ids", args.gpu_ids, "--save-firing-rate", "-1",
                   "--validate-baseline-path"]
            if dry:
                cmd.append("--dry-run")
            execute(cmd, dry_run=dry, expected=f"{group_root}/Seed*/{condition}/summary.pt")

        cue_conditions = SPEEDS.items() if args.experiment == "speed" else [("baseline", SPEEDS["baseline"])]
        for cue_label, (cue_speed, cue_phase) in cue_conditions:
            cmd = [sys.executable, str(collect), "--results-root", str(group_root),
                   "--training-seeds", args.seeds,
                   "--conditions", "Raw,Plasticity_only,Trajectory_trained",
                   "--prefixes", args.prefixes, "--replay-seeds", "paired",
                   "--rounds", str(args.replay_rounds), "--gpu-ids", args.gpu_ids,
                   "--tasks-per-gpu", str(args.tasks_per_gpu), "--speed", str(cue_speed),
                   "--phase-dur", str(cue_phase), "--training-speed-label", label,
                   "--cue-speed-label", cue_label]
            if dry:
                cmd.append("--dry-run")
            execute(cmd, dry_run=dry,
                    expected=f"{group_root}/Seed*/<condition>/summary_tr-{label}_cue-{cue_label}_prefix*_rp*.pt")

    manifest_path = root / "experiment_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] {manifest_path}")


if __name__ == "__main__":
    main()
