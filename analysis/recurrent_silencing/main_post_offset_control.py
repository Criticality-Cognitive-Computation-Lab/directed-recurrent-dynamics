#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SIM_DIR = Path(os.environ.get("SIM_DIR", Path(__file__).resolve().parents[2] / "simulation")).resolve()
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import torch
from config import STDPConfig
from input_gen import make_moving_tracks, make_prefix_occluded_tracks

from model_post_offset_control import PostOffsetControlNetwork


def str2bool(value):
    if isinstance(value, bool):
        return value
    if str(value).lower() in {"1", "true", "yes", "y"}:
        return True
    if str(value).lower() in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("boolean expected")


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent single-trial post-offset E->E control with stochastic rate-matching drive")
    parser.add_argument("--root", required=True)
    parser.add_argument("--name", default="control_data")
    parser.add_argument("--suffix", default="")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--input", choices=["prefix1", "prefix2", "prefix3", "prefix4", "tracks", "none"], required=True)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--init-weights", required=True)
    parser.add_argument("--silenced-weights", default="")
    parser.add_argument("--ee-silence-mode", choices=["post_offset", "all", "none"], default="post_offset")
    parser.add_argument("--drive-mean-e", type=float, default=0.0)
    parser.add_argument("--drive-mean-i", type=float, default=0.0)
    parser.add_argument("--drive-log-sigma", type=float, default=0.5)
    parser.add_argument("--drive-seed-offset", type=int, default=104729)
    parser.add_argument("--phase-dur", type=int, default=20)
    parser.add_argument("--amp", type=float, default=20.0)
    parser.add_argument("--rad", type=float, default=6.0)
    parser.add_argument("--bounds", default="0.1,0.9")
    parser.add_argument("--speed", type=float, default=0.15)
    parser.add_argument("--stable-since", type=int, default=1500)
    parser.add_argument("--save-v-traces", type=str2bool, default=False)
    parser.add_argument("--save-firing-rate", type=int, default=-1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.rounds != 1:
        raise ValueError("Use exactly one trial per process; use multiple replay seeds for independent repetitions.")
    if args.ee_silence_mode in {"post_offset", "all"} and not args.silenced_weights:
        raise ValueError("--silenced-weights is required for a silenced mode")
    if min(args.drive_mean_e, args.drive_mean_i, args.drive_log_sigma) < 0:
        raise ValueError("drive means and log sigma must be non-negative")

    cfg = STDPConfig()
    cfg.WE = 0.18
    cfg.random_seed = int(args.seed)
    cfg.use_stdp = False
    cfg.stable_since = int(args.stable_since)
    cfg.save_weights = False
    cfg.save_final_weights = False
    cfg.save_v_traces = bool(args.save_v_traces)
    cfg.save_firing_rate = int(args.save_firing_rate)
    cfg.file_suffix = args.suffix
    cfg.init_weights = str(Path(args.init_weights).resolve())
    cfg.silenced_weights = str(Path(args.silenced_weights).resolve()) if args.silenced_weights else ""
    cfg.ee_silence_mode = args.ee_silence_mode
    cfg.drive_mean_e = float(args.drive_mean_e)
    cfg.drive_mean_i = float(args.drive_mean_i)
    cfg.drive_log_sigma = float(args.drive_log_sigma)
    cfg.drive_seed_offset = int(args.drive_seed_offset)
    cfg.input_type = args.input
    cfg.results_dir = str(Path(args.root) / args.name)

    summary = Path(cfg.results_dir) / f"summary{args.suffix}.pt"
    spikes = Path(cfg.results_dir) / f"Spikes{args.suffix}.bin"
    if summary.exists() and spikes.exists() and not args.overwrite:
        print(f"[SKIP] {summary}", flush=True)
        return
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        summary.unlink(missing_ok=True)
        spikes.unlink(missing_ok=True)

    cfg.set_random_seed()
    bounds = [float(x) for x in args.bounds.split(",")]
    if args.input.startswith("prefix"):
        prefix = int(args.input.replace("prefix", ""))
        inp, patterns, ends = make_prefix_occluded_tracks(
            cfg,
            phase_duration=args.phase_dur,
            radius=args.rad,
            amp=args.amp,
            bounds=bounds,
            speed=args.speed,
            visible_prefix_segments=prefix,
            n_segments=5,
        )
        active = torch.any(inp != 0, dim=1)
        active_idx = torch.nonzero(active, as_tuple=False).flatten()
        if len(active_idx) == 0:
            raise RuntimeError("prefix input contains no active time steps")
        cfg.cue_offset_steps = int(active_idx[-1].item() + 1)
        cfg.visible_prefix_segments = prefix
        cfg.n_trajectory_segments = 5
    elif args.input == "tracks":
        inp, patterns, ends = make_moving_tracks(
            cfg, phase_duration=args.phase_dur, radius=args.rad, amp=args.amp,
            bounds=bounds, speed=args.speed,
        )
        cfg.cue_offset_steps = int(inp.shape[0])
        cfg.visible_prefix_segments = 5
        cfg.n_trajectory_segments = 5
    else:
        _, patterns, ends = make_moving_tracks(
            cfg, phase_duration=args.phase_dur, radius=args.rad, amp=0.0,
            bounds=bounds, speed=args.speed,
        )
        inp = torch.zeros((ends[-1], cfg.n_neurons), device=cfg.device)
        cfg.cue_offset_steps = 0
        cfg.visible_prefix_segments = 0
        cfg.n_trajectory_segments = 5

    cfg.phase_dur = int(args.phase_dur)
    cfg.I_ex = inp
    cfg.patterns = patterns
    cfg.phase_ends = ends
    cfg.input_cycle = int(inp.shape[0])
    cfg.steps = int(cfg.stable_since + cfg.input_cycle)

    print("[CONFIG]", {
        "input": args.input,
        "cycle": cfg.input_cycle,
        "cue_offset": cfg.cue_offset_steps,
        "mode": cfg.ee_silence_mode,
        "drive_mean_e": cfg.drive_mean_e,
        "drive_mean_i": cfg.drive_mean_i,
        "drive_log_sigma": cfg.drive_log_sigma,
    }, flush=True)
    network = PostOffsetControlNetwork(cfg).to(cfg.device)
    network(cfg.I_ex)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    main()
