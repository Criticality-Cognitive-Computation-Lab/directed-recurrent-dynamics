"""Detect spontaneous events that replay the independently estimated evoked firing order."""
from __future__ import annotations

from pathlib import Path
import argparse
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import kendalltau

from analysis_utils import (
    load_pooled_trial_spikes,
    paired_sample_paths,
    parse_seeds,
    sample_pair_exists,
)

DEFAULT_EXPERIMENTS = "Raw,Plasticity_only,Trajectory_trained"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=str, default=str(Path(__file__).resolve().parents[2] / "results"))
    parser.add_argument("--seeds", type=str, default="auto")
    parser.add_argument("--exp-names", type=str, default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dt-ms", type=float, default=0.1)
    parser.add_argument("--pool-size", type=int, default=5)
    parser.add_argument("--bin-ms", type=float, default=1.0)
    parser.add_argument("--smooth-ms", type=float, default=2.0)
    parser.add_argument("--top-k", type=int, default=150)
    parser.add_argument("--split-peak-tolerance-ms", type=float, default=8.0)
    parser.add_argument("--event-percentile", type=float, default=85.0)
    parser.add_argument("--min-event-ms", type=float, default=8.0)
    parser.add_argument("--max-event-ms", type=float, default=100.0)
    parser.add_argument("--merge-gap-ms", type=float, default=3.0)
    parser.add_argument("--pad-ms", type=float, default=5.0)
    parser.add_argument("--min-coverage", type=float, default=0.25)
    parser.add_argument("--n-order-shuffles", type=int, default=500)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--analysis-seed", type=int, default=20260715)
    return parser.parse_args()


def _ms_to_bins(ms: float, bin_ms: float, minimum: int = 1) -> int:
    return max(minimum, int(round(ms / bin_ms)))


def build_evoked_template(
    evoked_trials: np.ndarray,
    smooth_sigma_bins: float,
    top_k: int,
    peak_tolerance_bins: int,
) -> Dict:
    """Estimate a reliable evoked peak order from independent trial halves."""
    n_trials, n_units, n_bins = evoked_trials.shape
    if n_trials < 2:
        raise ValueError("At least two evoked trials are required for split-half template estimation.")

    smooth = gaussian_filter1d(evoked_trials, sigma=smooth_sigma_bins, axis=2, mode="reflect")
    half_a = smooth[::2].mean(axis=0)
    half_b = smooth[1::2].mean(axis=0)
    all_mean = smooth.mean(axis=0)

    peak_a = np.argmax(half_a, axis=1)
    peak_b = np.argmax(half_b, axis=1)
    peak_all = np.argmax(all_mean, axis=1)
    peak_strength = np.minimum(np.max(half_a, axis=1), np.max(half_b, axis=1))

    reliable = np.abs(peak_a - peak_b) <= peak_tolerance_bins
    reliable &= (peak_all > 0) & (peak_all < n_bins - 1)
    candidates = np.flatnonzero(reliable)
    if candidates.size < 5:
        raise RuntimeError(
            f"Too few reliable evoked units: {candidates.size}"
        )

    n_keep = min(top_k, candidates.size)
    chosen = candidates[
        np.argsort(peak_strength[candidates])[-n_keep:]
    ]
    chosen = chosen[
        np.argsort(peak_all[chosen], kind="stable")
    ]

    return {
        "selected_units": chosen.astype(np.int32),
        "template_peak_bins": peak_all[chosen].astype(np.int32),
        "template_heatmap": all_mean[chosen].astype(np.float32),
        "split_peak_difference": np.abs(peak_a[chosen] - peak_b[chosen]).astype(np.float32),
        "n_reliable_units": int(candidates.size),
    }


def _contiguous_segments(mask: np.ndarray) -> List[Tuple[int, int]]:
    padded = np.pad(mask.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    return list(zip(starts.tolist(), stops.tolist()))


def detect_candidate_events(
    population_activity: np.ndarray,
    percentile: float,
    min_bins: int,
    max_bins: int,
    merge_gap_bins: int,
    pad_bins: int,
) -> List[Tuple[int, int]]:
    threshold = float(np.percentile(population_activity, percentile))
    if threshold >= float(np.max(population_activity)):
        threshold = 0.95 * float(np.max(population_activity))
    mask = population_activity >= threshold
    segments = _contiguous_segments(mask)
    if not segments:
        return []

    merged: List[List[int]] = []
    for start, stop in segments:
        if merged and start - merged[-1][1] <= merge_gap_bins:
            merged[-1][1] = stop
        else:
            merged.append([start, stop])

    events: List[Tuple[int, int]] = []
    n_bins = population_activity.size
    for start, stop in merged:
        start = max(0, start - pad_bins)
        stop = min(n_bins, stop + pad_bins)
        duration = stop - start
        if duration < min_bins:
            continue
        if duration > max_bins:
            peak = start + int(np.argmax(population_activity[start:stop]))
            half = max_bins // 2
            start = max(0, peak - half)
            stop = min(n_bins, start + max_bins)
            start = max(0, stop - max_bins)
        events.append((start, stop))
    return events


def score_event(
    raw_selected: np.ndarray,
    smooth_selected: np.ndarray,
    start: int,
    stop: int,
    min_coverage: float,
    n_shuffles: int,
    rng: np.random.Generator,
) -> Dict | None:
    raw_event = raw_selected[:, start:stop]
    active = np.sum(raw_event, axis=1) > 0
    coverage = float(np.mean(active))
    if coverage < min_coverage or np.sum(active) < 5:
        return None

    event = smooth_selected[:, start:stop]
    peak_bins = np.argmax(event, axis=1)
    template_rank = np.arange(event.shape[0], dtype=float)
    tau = kendalltau(template_rank[active], peak_bins[active], variant="b").statistic
    if not np.isfinite(tau):
        return None

    null = np.empty(n_shuffles, dtype=np.float32)
    active_rank = template_rank[active]
    active_peak = peak_bins[active]
    for i in range(n_shuffles):
        null[i] = kendalltau(rng.permutation(active_rank), active_peak, variant="b").statistic
    null = np.nan_to_num(null, nan=0.0)
    p = float((1 + np.sum(null >= tau)) / (n_shuffles + 1))

    return {
        "start_bin": int(start),
        "stop_bin": int(stop),
        "duration_bins": int(stop - start),
        "coverage": coverage,
        "tau": float(tau),
        "shuffle_p": p,
        "heatmap": event.astype(np.float32),
    }



def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=float)
    if pvalues.size == 0:
        return pvalues
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    adjusted_ranked = ranked * pvalues.size / np.arange(1, pvalues.size + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.minimum(adjusted_ranked, 1.0)
    return adjusted

def analyze_pair(task: Dict, args: argparse.Namespace) -> Dict:
    bin_steps = _ms_to_bins(args.bin_ms, args.dt_ms)
    actual_bin_ms = bin_steps * args.dt_ms
    smooth_sigma_bins = args.smooth_ms / actual_bin_ms
    peak_tolerance_bins = _ms_to_bins(args.split_peak_tolerance_ms, actual_bin_ms)
    min_bins = _ms_to_bins(args.min_event_ms, actual_bin_ms)
    max_bins = _ms_to_bins(args.max_event_ms, actual_bin_ms)
    merge_gap_bins = _ms_to_bins(args.merge_gap_ms, actual_bin_ms, minimum=0)
    pad_bins = _ms_to_bins(args.pad_ms, actual_bin_ms, minimum=0)

    paths = task["paths"]
    evoked_trials, ev_cfg = load_pooled_trial_spikes(
        paths["tracks_summary"], paths["tracks_spikes"], args.pool_size, bin_steps
    )
    spontaneous_trials, sp_cfg = load_pooled_trial_spikes(
        paths["none_summary"], paths["none_spikes"], args.pool_size, bin_steps
    )
    if evoked_trials.shape != spontaneous_trials.shape:
        raise ValueError(
            f"Pooled shape mismatch for seed {task['seed']} {task['exp_name']}: "
            f"{evoked_trials.shape} vs {spontaneous_trials.shape}"
        )

    template = build_evoked_template(
        evoked_trials,
        smooth_sigma_bins=smooth_sigma_bins,
        top_k=args.top_k,
        peak_tolerance_bins=peak_tolerance_bins,
    )
    selected = template["selected_units"]

    rng = np.random.default_rng(args.analysis_seed + 1009 * task["seed"] + 100_003 * task["exp_index"])
    events: List[Dict] = []
    for trial_idx in range(spontaneous_trials.shape[0]):
        raw = spontaneous_trials[trial_idx]
        smooth = gaussian_filter1d(raw, sigma=smooth_sigma_bins, axis=1, mode="reflect")
        population = smooth.sum(axis=0)
        candidates = detect_candidate_events(
            population,
            percentile=args.event_percentile,
            min_bins=min_bins,
            max_bins=max_bins,
            merge_gap_bins=merge_gap_bins,
            pad_bins=pad_bins,
        )
        for start, stop in candidates:
            scored = score_event(
                raw[selected], smooth[selected], start, stop,
                min_coverage=args.min_coverage,
                n_shuffles=args.n_order_shuffles,
                rng=rng,
            )
            if scored is not None:
                scored["trial"] = trial_idx
                events.append(scored)

    if events:
        q_values = benjamini_hochberg(np.asarray([e["shuffle_p"] for e in events]))
        for event, q_value in zip(events, q_values):
            event["shuffle_q"] = float(q_value)
    significant = [e for e in events if e["tau"] > 0 and e.get("shuffle_q", 1.0) < args.alpha]
    duration_s = spontaneous_trials.shape[0] * sp_cfg["input_cycle"] * args.dt_ms / 1000.0

    strongest_event = None
    if significant:
        # Replay strength combines sequence fidelity and population participation.
        # This favors clear diagonal events involving a broad fraction of the
        # independently selected evoked-order units.
        for event in significant:
            event["replay_strength"] = float(event["tau"] * event["coverage"])
        strongest_event = max(
            significant,
            key=lambda e: (
                float(e["replay_strength"]),
                float(e["tau"]),
                -float(e.get("shuffle_q", 1.0)),
            ),
        )

    return {
        "seed": task["seed"],
        "exp_name": task["exp_name"],
        "n_selected_units": int(selected.size),
        "n_candidate_events": int(len(events)),
        "n_ordered_events": int(len(significant)),
        "candidate_event_rate_hz": float(len(events) / duration_s) if duration_s > 0 else np.nan,
        "ordered_event_rate_hz": float(len(significant) / duration_s) if duration_s > 0 else np.nan,
        # Undefined when there were no scoreable candidate events; retain NA rather than
        # conflating no opportunities with a measured zero ordered fraction.
        "ordered_event_fraction": float(len(significant) / len(events)) if events else np.nan,
        "median_tau_all": float(np.median([e["tau"] for e in events])) if events else np.nan,
        "median_tau_ordered": float(np.median([e["tau"] for e in significant])) if significant else np.nan,
        "median_coverage_ordered": float(np.median([e["coverage"] for e in significant])) if significant else np.nan,
        "recording_duration_s": float(duration_s),
        "bin_ms": float(actual_bin_ms),
        "template_heatmap": template["template_heatmap"],
        "strongest_event": strongest_event,
    }


def _worker(task: Dict, args: argparse.Namespace) -> Dict:
    print(f"[RUN] Seed {task['seed']} {task['exp_name']}", flush=True)
    result = analyze_pair(task, args)
    print(
        f"[DONE] Seed {task['seed']} {task['exp_name']}: "
        f"ordered={result['n_ordered_events']}, rate={result['ordered_event_rate_hz']:.3f} Hz",
        flush=True,
    )
    return result


def main() -> None:
    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        pass

    args = parse_args()
    exp_names = [x.strip() for x in args.exp_names.split(",") if x.strip()]
    if args.output_dir is None:
        args.output_dir = os.path.join(args.results_root, "sequence_events")
    os.makedirs(args.output_dir, exist_ok=True)

    seeds = parse_seeds(args.seeds, args.results_root, exp_names)
    tasks: List[Dict] = []
    for exp_index, exp_name in enumerate(exp_names):
        for seed in seeds:
            if sample_pair_exists(args.results_root, seed, exp_name):
                tasks.append(
                    {
                        "seed": seed,
                        "exp_name": exp_name,
                        "exp_index": exp_index,
                        "paths": paired_sample_paths(args.results_root, seed, exp_name),
                    }
                )

    if not tasks:
        raise RuntimeError("No complete replay pairs were found.")

    results: List[Dict] = []
    max_workers = min(max(1, args.workers), len(tasks))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_worker, task, args) for task in tasks]
        for future in as_completed(futures):
            results.append(future.result())

    scalar_rows = []
    strongest_payload = []
    for result in results:
        scalar_rows.append({k: v for k, v in result.items() if k not in ("template_heatmap", "strongest_event")})
        event = result["strongest_event"]
        if event is not None:
            strongest_payload.append(
                {
                    "seed": result["seed"],
                    "exp_name": result["exp_name"],
                    "template_heatmap": result["template_heatmap"],
                    "event_heatmap": event["heatmap"],
                    "tau": event["tau"],
                    "coverage": event["coverage"],
                    "replay_strength": event.get("replay_strength", event["tau"] * event["coverage"]),
                    "shuffle_p": event["shuffle_p"],
                    "shuffle_q": event.get("shuffle_q", np.nan),
                    "trial": event.get("trial", -1),
                    "start_bin": event.get("start_bin", -1),
                    "stop_bin": event.get("stop_bin", -1),
                    "bin_ms": result["bin_ms"],
                }
            )

    metrics = pd.DataFrame(scalar_rows).sort_values(["seed", "exp_name"])
    metrics_path = os.path.join(args.output_dir, "sequence_event_metrics.csv")
    metrics.to_csv(metrics_path, index=False)
    np.savez_compressed(
        os.path.join(args.output_dir, "strongest_sequence_events.npz"),
        data=np.asarray(strongest_payload, dtype=object),
    )
    print(f"[DONE] Saved {metrics_path}")


if __name__ == "__main__":
    main()
