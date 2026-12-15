from pathlib import Path
import os
import sys
import time
import argparse
import torch
import pandas as pd
import shutil
from datetime import datetime

from config import STDPConfig
from model import STDPNetwork
from input_gen import (
    make_moving_tracks,
    make_skipped_tracks,
    make_falling_tracks,
    make_early_tracks,
    make_reversed_tracks,
    make_orthogonal_tracks,
    make_turn90_tracks,
    make_abrupt_stop_tracks,
    make_occluded_tracks,
    make_prefix_occluded_tracks,
    make_shuffled_tracks,
    validate_baseline_track_positions,
    generate_input,
)

def update_ledger(cfg, root, comment=""):
    if not os.path.exists(root):
        os.makedirs(root)
    current_log_file = os.path.join(root, "experiment_log.csv")
    
    record = {
        "WE": cfg.WE, 
        "Steps": cfg.steps,
        "STDP": cfg.use_stdp,
        "Seed": cfg.random_seed,
        "Input Cycle": cfg.input_cycle,
        "Input": getattr(cfg, 'input_type', 'None'),
        "results_dir": cfg.results_dir,
        "Comment": comment
    }
    
    df = pd.DataFrame([record])
    hdr = not os.path.exists(current_log_file)
    df.to_csv(current_log_file, mode='a', header=hdr, index=False)
    print(f"[LOG] Recorded in {current_log_file}")

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def main():
    parser = argparse.ArgumentParser(description="NeuroFlow Runner")
    parser.add_argument("--name", type=str, default="Sample", help="Experiment name")
    parser.add_argument("--comment", type=str, default="", help="Description")
    parser.add_argument("--root", type=str, default=str(Path(__file__).resolve().parents[1] / "results"), help="Root directory for results") 
    parser.add_argument("--we", type=float, default=0.18, help="Override WE")
    parser.add_argument("--steps", type=int, default=None, help="Override Steps (if None, auto-calculated)")
    parser.add_argument("--seed", type=int, default=None, help="Override Seed")
    parser.add_argument("--use_stdp", type=str2bool, default=True, help="Use STDP")
    parser.add_argument("--input", type=str, default="none", 
                        choices=["tracks", "skip_tracks", "fall_tracks", "skip_fall_tracks",
                                "early_tracks", "early_fall_tracks", "reversed_tracks",
                                "orthogonal_tracks", "turn90_tracks", "abrupt_stop_tracks",
                                "occluded_seg3", "occluded_seg4", "occluded_seg5",
                                "prefix1", "prefix2", "prefix3", "prefix4",
                                "shuffled_tracks", "none"],
                        help="Input trajectory type")
    parser.add_argument("--A_plus", type=float, default=0.015, help="STDP A_plus parameter")
    parser.add_argument("--A_minus", type=float, default=0.005, help="STDP A_minus parameter")
    parser.add_argument("--tau_plus", type=float, default=20.0, help="STDP tau_plus parameter")
    parser.add_argument("--tau_minus", type=float, default=30.0, help="STDP tau_minus parameter")
    parser.add_argument("--phase_dur", type=int, default=20, help="Duration per phase")
    parser.add_argument("--amp", type=float, default=20.0, help="Stimulus amplitude")
    parser.add_argument("--rad", type=float, default=6.0, help="Stimulus radius")
    parser.add_argument("--bounds", type=str, default="0.1,0.9", help="Tracks bounds (e.g. '0.2,0.8')")
    parser.add_argument("--speed", type=float, default=0.15, help="Speed of moving tracks (pixels/ms)")
    parser.add_argument("--shuffle_seed", type=int, default=None, help="Fixed patch-order seed for shuffled_tracks (defaults to --seed)")
    parser.add_argument("--validate_baseline_path", type=str2bool, default=False, help="Require exact baseline spatial centers")
    parser.add_argument("--acc", type=float, default=0.0001, help="Acceleration for falling tracks (pixels/ms^2)")
    parser.add_argument("--initial_speed", type=float, default=0.0, help="Initial speed for falling tracks (pixels/ms)")
    parser.add_argument("--init_weights", type=str, default=None, help="Path to initial weights file")
    parser.add_argument("--save_interval", type=int, default=1, help="Interval for saving data")
    parser.add_argument("--save_weights", type=str2bool, default=True, help="Save the entire connectivity matrix")
    parser.add_argument("--save_final_weights", type=str2bool, default=False, help="Save final weights after simulation")
    parser.add_argument("--save_v_traces", type=str2bool, default=False, help="Save dense membrane potential traces (large I/O)")
    parser.add_argument("--suffix", type=str, default="", help="Suffix for output files (e.g. '_replay')")
    parser.add_argument("--rounds", type=int, default=150, help="Number of input cycles to run (default: 100)")
    parser.add_argument("--save_firing_rate", type=int, default=-1, help="Bin size for recording firing rates (spike counts). If > 0, saves spike counts every N steps. Default: -1 (disabled)")
    parser.add_argument("--stable_since", type=int, default=None, help="Time in ms after which data recording starts (default: 1500ms)")
    args = parser.parse_args()
    
    RESULTS_ROOT = args.root
    cfg = STDPConfig()
    
    if args.we is not None: cfg.WE = args.we
    if args.steps is not None: cfg.steps = args.steps
    if args.seed is not None: cfg.random_seed = args.seed
    if args.stable_since is not None: cfg.stable_since = args.stable_since
    if args.save_interval is not None: cfg.save_interval = args.save_interval
    
    cfg.use_stdp = args.use_stdp
    cfg.A_plus = args.A_plus
    cfg.A_minus = args.A_minus
    cfg.tau_plus = args.tau_plus
    cfg.tau_minus = args.tau_minus
    
    cfg.save_weights = args.save_weights
    cfg.save_final_weights = args.save_final_weights
    cfg.save_v_traces = args.save_v_traces
    cfg.file_suffix = args.suffix
    cfg.save_firing_rate = args.save_firing_rate
    cfg.stimulus_speed = args.speed
    cfg.stimulus_phase_duration = args.phase_dur
    cfg.stimulus_amplitude = args.amp
    cfg.stimulus_radius = args.rad
    cfg.stimulus_bounds = args.bounds
    cfg.rounds = args.rounds

    if args.init_weights is not None: cfg.init_weights = args.init_weights

    # Learning and replay results are designed to be stored in the same folder
    results_dir = os.path.join(RESULTS_ROOT, f"{args.name}")
    cfg.results_dir = results_dir
    cfg.input_type = args.input.capitalize()

    summary_final = os.path.join(cfg.results_dir, f"summary{args.suffix}.pt")
    if os.path.exists(summary_final):
        print(
            f"[SKIP] Completed run found: {summary_final} already exists. "
            "Skipping simulation.",
            flush=True,
        )
        return

    # run cleanup if we're starting a new learning session
    if os.path.exists(cfg.results_dir) and args.suffix == "":
        shutil.rmtree(cfg.results_dir)
    if not os.path.exists(cfg.results_dir):
        os.makedirs(cfg.results_dir, exist_ok=True)
    
    cfg.set_random_seed()

    print(f"\nGenerating Input: {args.input}...")
    I_ex, pats, ends = None, None, None

    if args.validate_baseline_path and args.input != "none":
        bounds_list = [float(x) for x in args.bounds.split(',')]
        centers = validate_baseline_track_positions(
            cfg.grid_size, args.phase_dur, bounds_list, args.speed
        )
        cfg.trajectory_centers = centers
        print(f"[VALIDATE] Spatial path matches baseline ({len(centers)} positions).", flush=True)

    if args.input == 'tracks':
        bounds_list = [float(x) for x in args.bounds.split(',')]
        I_ex, pats, ends = make_moving_tracks(
            cfg, 
            phase_duration=args.phase_dur, 
            radius=args.rad, 
            amp=args.amp,
            bounds=bounds_list,
            speed=args.speed
        )
    elif args.input == 'shuffled_tracks':
        bounds_list = [float(x) for x in args.bounds.split(',')]
        permutation_seed = args.seed if args.shuffle_seed is None else args.shuffle_seed
        I_ex, pats, ends, permutation = make_shuffled_tracks(
            cfg, phase_duration=args.phase_dur, radius=args.rad, amp=args.amp,
            bounds=bounds_list, speed=args.speed, permutation_seed=permutation_seed,
        )
        cfg.shuffle_seed = int(permutation_seed)
        cfg.patch_permutation = permutation
    elif args.input == 'skip_tracks':
        bounds_list = [float(x) for x in args.bounds.split(',')]
        I_ex, pats, ends = make_skipped_tracks(
            cfg, 
            phase_duration=args.phase_dur, 
            radius=args.rad, 
            amp=args.amp,
            bounds=bounds_list,
            speed=args.speed
        )
    elif args.input == 'fall_tracks':
        bounds_list = [float(x) for x in args.bounds.split(',')]
        I_ex, pats, ends = make_falling_tracks(
            cfg, 
            phase_duration=args.phase_dur, 
            radius=args.rad, 
            amp=args.amp,
            bounds=bounds_list,
            gravity_acc=args.acc,
            initial_speed=args.initial_speed,
        )
    elif args.input == 'skip_fall_tracks':
        bounds_list = [float(x) for x in args.bounds.split(',')]
        I_ex, pats, ends = make_skipped_tracks(
            cfg, 
            phase_duration=args.phase_dur, 
            radius=args.rad, 
            amp=args.amp,
            bounds=bounds_list,
            gravity_acc=args.acc,
            initial_speed=args.initial_speed,
            mode='falling'
        )
    elif args.input == "early_tracks":
        bounds_list = [float(x) for x in args.bounds.split(',')]
        I_ex, pats, ends = make_early_tracks(
            cfg, 
            phase_duration=args.phase_dur, 
            radius=args.rad, 
            amp=args.amp,
            bounds=bounds_list,
            speed=args.speed
        )
    elif args.input == "early_fall_tracks":
        bounds_list = [float(x) for x in args.bounds.split(',')]
        I_ex, pats, ends = make_early_tracks(
            cfg, 
            phase_duration=args.phase_dur, 
            radius=args.rad, 
            amp=args.amp,
            bounds=bounds_list,
            gravity_acc=args.acc,
            initial_speed=args.initial_speed,
            mode='falling'
        )
    elif args.input == 'reversed_tracks':
        bounds_list = [float(x) for x in args.bounds.split(',')]
        I_ex, pats, ends = make_reversed_tracks(
            cfg, 
            phase_duration=args.phase_dur, 
            radius=args.rad, 
            amp=args.amp,
            bounds=bounds_list,
            speed=args.speed
        )
    elif args.input == 'orthogonal_tracks':
        bounds_list = [float(x) for x in args.bounds.split(',')]
        I_ex, pats, ends = make_orthogonal_tracks(
            cfg, 
            phase_duration=args.phase_dur, 
            radius=args.rad, 
            amp=args.amp,
            bounds=bounds_list,
            speed=args.speed
        )
    elif args.input == 'turn90_tracks':
        bounds_list = [float(x) for x in args.bounds.split(',')]
        I_ex, pats, ends = make_turn90_tracks(
            cfg, 
            phase_duration=args.phase_dur, 
            radius=args.rad, 
            amp=args.amp,
            bounds=bounds_list,
            speed=args.speed
        )
    elif args.input == 'abrupt_stop_tracks':
        bounds_list = [float(x) for x in args.bounds.split(',')]
        I_ex, pats, ends = make_abrupt_stop_tracks(
            cfg, 
            phase_duration=args.phase_dur, 
            radius=args.rad, 
            amp=args.amp,
            bounds=bounds_list,
            speed=args.speed,
            stop_fraction=0.5
        )
    
    elif args.input == 'occluded_seg3':
        bounds_list = [float(x) for x in args.bounds.split(',')]
        I_ex, pats, ends = make_occluded_tracks(
            cfg, 
            phase_duration=args.phase_dur, 
            radius=args.rad, 
            amp=args.amp, 
            bounds=bounds_list, 
            speed=args.speed, 
            occlude_segment=3
        )
    elif args.input == 'occluded_seg4':
        bounds_list = [float(x) for x in args.bounds.split(',')]
        I_ex, pats, ends = make_occluded_tracks(
            cfg, 
            phase_duration=args.phase_dur, 
            radius=args.rad, 
            amp=args.amp, 
            bounds=bounds_list, 
            speed=args.speed, 
            occlude_segment=4
        )
    elif args.input == 'occluded_seg5':
        bounds_list = [float(x) for x in args.bounds.split(',')]
        I_ex, pats, ends = make_occluded_tracks(
            cfg, 
            phase_duration=args.phase_dur, 
            radius=args.rad, 
            amp=args.amp, 
            bounds=bounds_list, 
            speed=args.speed, 
            occlude_segment=5
        )
    elif args.input in ('prefix1', 'prefix2', 'prefix3', 'prefix4'):
        bounds_list = [float(x) for x in args.bounds.split(',')]
        visible_prefix = int(args.input.replace('prefix', ''))
        I_ex, pats, ends = make_prefix_occluded_tracks(
            cfg,
            phase_duration=args.phase_dur,
            radius=args.rad,
            amp=args.amp,
            bounds=bounds_list,
            speed=args.speed,
            visible_prefix_segments=visible_prefix,
            n_segments=5,
        )
        cfg.visible_prefix_segments = visible_prefix
        cfg.n_trajectory_segments = 5
        cfg.prefix_input_convention = 'segments_1_to_k_visible_remaining_hidden'
        
    cfg.I_ex = I_ex
    cfg.patterns = pats
    cfg.phase_ends = ends
    
    if cfg.I_ex is not None:
        cfg.input_cycle = cfg.I_ex.shape[0]
        cfg.steps = int(cfg.input_cycle * args.rounds + cfg.stable_since)
        print(f"[Auto-Steps] Input cycle={cfg.input_cycle}, Rounds={args.rounds}, setting steps={cfg.steps}")
    else:
        assert cfg.steps % 10 == 0, "Check the steps value."
        cfg.input_cycle = (cfg.steps - cfg.stable_since) // 10
    
    print(f"Starting Simulation: {args.name}")
    print(f"           Root: {cfg.results_dir}")
    print(f"           Steps: {cfg.steps} | Device: {cfg.device}")
    print(f"           STDP: {cfg.use_stdp} | Type: {'Learning' if args.suffix == '' else 'Replay'}")
    
    start_t = time.time()
    net = STDPNetwork(cfg).to(cfg.device)
    with torch.no_grad():
        net(cfg.I_ex)
    duration = time.time() - start_t
    print(f"Simulation finished in {duration:.2f}s")
    
    update_ledger(cfg, RESULTS_ROOT, args.comment)
    print(f"Done. Results: {results_dir}")

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
    
if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    main()
