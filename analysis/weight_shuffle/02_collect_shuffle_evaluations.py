#!/usr/bin/env python3
"""Collect partial-cue, full-trajectory, and no-input evaluations for shuffled weights."""
from __future__ import annotations

from pathlib import Path
import argparse
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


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


@dataclass
class Task:
    seed: int
    variant: str
    prefix: Optional[int]
    replay_label: Optional[int]
    simulation_seed: int
    root: Path
    name: str
    weights: Path
    suffix: str
    rounds: int
    steps: Optional[int]
    output_summary: Path
    output_spikes: Path


def build_tasks(args) -> List[Task]:
    root = Path(args.results_root)
    tasks: List[Task] = []
    for seed in parse_ints(args.seeds):
        seed_root = root / f'Seed{seed}'
        exp = seed_root / args.condition
        weights = exp / 'Weights_final.bin'
        if not weights.exists():
            print(f'[WAIT] missing {weights}', flush=True)
            continue
        if args.collect_prefix:
            out = exp / args.replay_subdir
            out.mkdir(parents=True, exist_ok=True)
            for prefix in parse_ints(args.prefixes):
                for rp in parse_ints(args.replay_seeds):
                    suffix = f'_prefix{prefix}_rp{rp}'
                    summary = out / f'summary{suffix}.pt'
                    spikes = out / f'Spikes{suffix}.bin'
                    if summary.exists() and spikes.exists() and not args.overwrite:
                        continue
                    tasks.append(Task(
                        seed=seed,
                        variant=f'prefix{prefix}',
                        prefix=prefix,
                        replay_label=rp,
                        simulation_seed=rp + seed * args.seed_stride,
                        root=exp,
                        name=args.replay_subdir,
                        weights=weights,
                        suffix=suffix,
                        rounds=args.prefix_rounds,
                        steps=None,
                        output_summary=summary,
                        output_spikes=spikes,
                    ))
        if args.collect_tracks:
            suffix = '_tracks'
            summary = exp / f'summary{suffix}.pt'
            spikes = exp / f'Spikes{suffix}.bin'
            if args.overwrite or not (summary.exists() and spikes.exists()):
                tasks.append(Task(seed, 'tracks', None, None, seed, seed_root, args.condition,
                                  weights, suffix, args.evoked_rounds, None, summary, spikes))
        if args.collect_none:
            suffix = '_none'
            summary = exp / f'summary{suffix}.pt'
            spikes = exp / f'Spikes{suffix}.bin'
            steps = args.stable_since + args.input_cycle * args.spontaneous_rounds
            if args.overwrite or not (summary.exists() and spikes.exists()):
                tasks.append(Task(seed, 'none', None, None, seed, seed_root, args.condition,
                                  weights, suffix, args.spontaneous_rounds, steps, summary, spikes))
    return tasks


def cleanup(task: Task):
    task.output_summary.unlink(missing_ok=True)
    task.output_spikes.unlink(missing_ok=True)
    output_dir = task.output_summary.parent
    for stem in ('V_trace', 'Weights', 'Weights_final', 'Firing_rate'):
        (output_dir / f'{stem}{task.suffix}.bin').unlink(missing_ok=True)


def run_task(task: Task, args, gpu_q: queue.Queue):
    gpu = gpu_q.get()
    try:
        if args.overwrite:
            cleanup(task)
        cmd = [
            args.python, args.main_py,
            '--root', str(task.root),
            '--name', task.name,
            '--seed', str(task.simulation_seed),
            '--use_stdp', 'False',
            '--input', task.variant,
            '--rounds', str(task.rounds),
            '--init_weights', str(task.weights),
            '--phase_dur', str(args.phase_dur),
            '--amp', str(args.amp),
            '--rad', str(args.radius),
            '--bounds', args.bounds,
            '--speed', str(args.speed),
            '--save_weights', 'False',
            '--save_final_weights', 'False',
            '--save_v_traces', 'False',
            '--save_firing_rate', '-1',
            '--suffix', task.suffix,
        ]
        if task.steps is not None:
            cmd.extend(['--steps', str(task.steps)])
        label = f'Seed{task.seed} {task.variant}'
        if task.replay_label is not None:
            label += f' rp{task.replay_label}'
        if args.dry_run:
            print('[DRY]', ' '.join(cmd), flush=True)
            return
        log_dir = Path(args.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log = log_dir / f'{task.seed}_{task.variant}_{task.replay_label if task.replay_label is not None else "base"}.out'
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        print(f'[RUN] {label} on GPU {gpu}', flush=True)
        with log.open('w', encoding='utf-8') as f:
            proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f'{label} failed ({proc.returncode}); see {log}')
        if not task.output_summary.exists() or not task.output_spikes.exists():
            raise RuntimeError(f'{label} missing expected output')
        print(f'[DONE] {label}', flush=True)
    finally:
        gpu_q.put(gpu)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--main-py', default=str(Path(__file__).resolve().parents[2] / "simulation" / "main.py"))
    p.add_argument('--results-root', default=str(Path(__file__).resolve().parents[2] / "results"))
    p.add_argument('--seeds', default='0-49')
    p.add_argument('--condition', default='Trajectory_shuffled')
    p.add_argument('--replay-subdir', default='decoder_data')
    p.add_argument('--replay-seeds', default='10000-10019')
    p.add_argument('--prefixes', default='1,2,3,4')
    p.add_argument('--prefix-rounds', type=int, default=20)
    p.add_argument('--evoked-rounds', type=int, default=10)
    p.add_argument('--spontaneous-rounds', type=int, default=10)
    p.add_argument('--stable-since', type=int, default=1500)
    p.add_argument('--input-cycle', type=int, default=1320)
    p.add_argument('--seed-stride', type=int, default=100000)
    p.add_argument('--phase-dur', type=int, default=20)
    p.add_argument('--amp', type=float, default=20.0)
    p.add_argument('--radius', type=float, default=6.0)
    p.add_argument('--bounds', default='0.1,0.9')
    p.add_argument('--speed', type=float, default=0.15)
    p.add_argument('--gpu-ids', default=os.environ.get('CUDA_VISIBLE_DEVICES', '0,1,2,3,4,5'))
    p.add_argument('--tasks-per-gpu', type=int, default=1)
    p.add_argument('--log-dir', default=str(Path(__file__).resolve().parents[2] / "results/shuffle_control/logs/collection"))
    p.add_argument('--no-prefix', dest='collect_prefix', action='store_false')
    p.add_argument('--no-tracks', dest='collect_tracks', action='store_false')
    p.add_argument('--no-none', dest='collect_none', action='store_false')
    p.set_defaults(collect_prefix=True, collect_tracks=True, collect_none=True)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    if not Path(args.main_py).exists():
        raise FileNotFoundError(args.main_py)
    tasks = build_tasks(args)
    print(f'[INFO] {len(tasks)} tasks', flush=True)
    if not tasks:
        return
    gpus = [x.strip() for x in args.gpu_ids.split(',') if x.strip()]
    if not gpus:
        raise RuntimeError('No GPUs supplied')
    q: queue.Queue = queue.Queue()
    for gpu in gpus:
        for _ in range(max(1, args.tasks_per_gpu)):
            q.put(gpu)
    max_workers = min(len(tasks), len(gpus) * max(1, args.tasks_per_gpu))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(run_task, task, args, q) for task in tasks]
        for future in as_completed(futures):
            future.result()
    print(f'[DONE] collection in {(time.time()-t0)/60:.1f} min')


if __name__ == '__main__':
    main()
