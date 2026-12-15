#!/usr/bin/env python3
"""Fixed-template absolute trajectory accuracy for tagged partial-cue replays."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, wilcoxon

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
sys.path.insert(0, str(ANALYSIS / "partial_cue_completion"))
sys.path.insert(0, str(ANALYSIS / "recurrent_silencing"))
from completion_utils import parse_int_list, sparse_spikes_to_trial_counts  # noqa: E402
from control_analysis_utils import bootstrap_median  # noqa: E402
from importlib.util import module_from_spec, spec_from_file_location

spec = spec_from_file_location("silencing_analysis", ANALYSIS / "recurrent_silencing" / "05_analyze_silencing_completion.py")
silencing = module_from_spec(spec)
spec.loader.exec_module(silencing)

METRICS = [
    "cue_off_path_minus_offpath", "cue_off_trajectory_selectivity",
    "cue_off_position_tracking_tau", "cue_off_forward_minus_reverse",
    "decoded_position_mae", "signed_position_bias", "decoded_vs_expected_slope",
    "decoded_position_vs_time_slope", "decoded_slope_minus_cue_expected",
    "decoded_slope_minus_training_expected", "valid_decoding_fraction", "endpoint_error",
]


def load(path):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def holm(values):
    p = np.asarray(values, float); order = np.argsort(p); out = np.empty_like(p); running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx]); out[idx] = min(1.0, running)
    return out


def decode(activity, cfg, prefix, phase, pool, bin_steps, path_radius, off_shift):
    base = silencing.fixed_trajectory_metrics(
        activity, cfg, prefix, pool=pool, bin_steps=bin_steps,
        path_radius=path_radius, off_shift=off_shift,
    )
    grid = int(cfg.get("grid_size", 250)); n_positions = int(cfg["input_cycle"]) // phase
    centers = silencing.path_centers(n_positions)
    coords = silencing.unit_centers(grid, pool)
    path, off = silencing.fixed_masks(coords, centers, grid=grid, path_radius=path_radius, off_shift=off_shift)
    evidence = path @ activity - off @ activity
    times = (np.arange(activity.shape[1]) + 0.5) * bin_steps
    expected = np.minimum((times // phase).astype(int), n_positions - 1).astype(float)
    segment = np.minimum((expected / (n_positions / 5.0)).astype(int), 4) + 1
    hidden = segment > prefix
    positive = np.maximum(evidence, 0.0); weights = positive.sum(axis=0)
    decoded = np.full(activity.shape[1], np.nan)
    valid = np.isfinite(weights) & (weights > 0)
    decoded[valid] = (np.arange(n_positions)[:, None] * positive[:, valid]).sum(axis=0) / weights[valid]
    use = hidden & valid; error = decoded - expected
    slope = np.nan
    if use.sum() >= 2 and np.ptp(expected[use]) > 0:
        slope = float(np.polyfit(expected[use], decoded[use], 1)[0])
    endpoint = np.nan
    if np.any(hidden) and expected[np.flatnonzero(hidden)[-1]] >= n_positions - 1:
        endpoint = float(decoded[np.flatnonzero(hidden)[-1]] - (n_positions - 1)) if valid[np.flatnonzero(hidden)[-1]] else np.nan
    base.update({
        "decoded_position_mae": float(np.nanmean(np.abs(error[use]))) if use.any() else np.nan,
        "decoded_position_mae_lattice": float(np.nanmean(np.abs(error[use])) * 3.0) if use.any() else np.nan,
        "signed_position_bias": float(np.nanmean(error[use])) if use.any() else np.nan,
        "decoded_vs_expected_slope": slope,
        "decoded_position_vs_time_slope": float(np.polyfit(times[use], decoded[use], 1)[0]) if use.sum() >= 2 else np.nan,
        "valid_decoding_fraction": float(use.sum() / max(1, hidden.sum())),
        "n_valid_hidden_bins": int(use.sum()), "n_hidden_bins": int(hidden.sum()),
        "endpoint_error": endpoint,
    })
    trace = pd.DataFrame({"time_step": times, "expected_position": expected,
                          "decoded_position": decoded, "hidden": hidden, "valid": valid})
    return base, trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True); p.add_argument("--output-dir", required=True)
    p.add_argument("--seeds", default=None); p.add_argument("--prefixes", default=None)
    p.add_argument("--pool-size", type=int, default=5); p.add_argument("--bin-steps", type=int, default=10)
    p.add_argument("--path-radius", type=float, default=8.0); p.add_argument("--off-shift", type=float, default=35.0)
    args = p.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8")); out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    seeds = parse_int_list(args.seeds or manifest["seeds"]); prefixes = parse_int_list(args.prefixes or manifest["prefixes"])
    speed_map = {"slow": (0.075, 40), "baseline": (0.15, 20), "fast": (0.30, 10)}
    rows, traces, missing = [], [], []
    for group in manifest["groups"]:
        train_label = group["label"]; root = Path(group["root"])
        cue_items = speed_map.items() if manifest["experiment"] == "speed" else [("baseline", speed_map["baseline"])]
        for cue_label, (cue_speed, cue_phase) in cue_items:
            for seed in seeds:
                for condition in group["conditions"]:
                    for prefix in prefixes:
                        suffix = f"_tr-{train_label}_cue-{cue_label}_prefix{prefix}_rp{seed}"
                        exp = root / f"Seed{seed}" / condition
                        summary, spikes = exp / f"summary{suffix}.pt", exp / f"Spikes{suffix}.bin"
                        if not summary.exists() or not spikes.exists():
                            missing.append({"training_speed": train_label, "cue_speed": cue_label, "seed": seed,
                                            "condition": condition, "prefix": prefix, "summary": str(summary), "spikes": str(spikes)})
                            continue
                        cfg = dict(load(summary)["config"])
                        X = sparse_spikes_to_trial_counts(spikes, grid_size=int(cfg.get("grid_size", 250)),
                            pool_size=args.pool_size, stable_since=int(cfg.get("stable_since", 1500)),
                            input_cycle=int(cfg["input_cycle"]), steps=int(cfg["steps"]), bin_steps=args.bin_steps)
                        metrics, trace = decode(X.mean(axis=0), cfg, prefix, cue_phase, args.pool_size,
                                                args.bin_steps, args.path_radius, args.off_shift)
                        metrics["cue_expected_position_slope"] = 1.0 / cue_phase
                        metrics["training_expected_position_slope"] = 1.0 / float(group["phase_duration"])
                        metrics["decoded_slope_minus_cue_expected"] = metrics["decoded_position_vs_time_slope"] - metrics["cue_expected_position_slope"]
                        metrics["decoded_slope_minus_training_expected"] = metrics["decoded_position_vs_time_slope"] - metrics["training_expected_position_slope"]
                        key = {"training_seed": seed, "condition": condition, "training_speed": train_label,
                               "training_speed_value": group["speed"], "training_phase_duration": group["phase_duration"],
                               "cue_speed": cue_label, "cue_speed_value": cue_speed, "cue_phase_duration": cue_phase,
                               "prefix": prefix, "rounds": int((int(cfg["steps"])-int(cfg.get("stable_since",1500)))//int(cfg["input_cycle"])),
                               "input_cycle": int(cfg["input_cycle"]), "n_replays_averaged": int(X.shape[0])}
                        rows.append({**key, **metrics}); trace = trace.assign(**key); traces.append(trace)
    pd.DataFrame(missing).to_csv(out / "missing_inputs.csv", index=False)
    if not rows:
        raise RuntimeError(f"No complete tagged replay inputs; see {out/'missing_inputs.csv'}")
    seed_df = pd.DataFrame(rows); seed_df.to_csv(out / "trajectory_accuracy_by_seed.csv", index=False)
    trace_df = pd.concat(traces, ignore_index=True); trace_df.to_csv(out / "decoded_position_traces.csv", index=False)
    summary_rows, test_rows = [], []
    keys = ["training_speed", "cue_speed", "prefix"]
    for group_key, sub in seed_df.groupby(keys):
        for metric in METRICS:
            for condition, values in sub.groupby("condition"):
                med, lo, hi = bootstrap_median(values[metric].to_numpy(float), seed=3101)
                summary_rows.append(dict(zip(keys, group_key), metric=metric, condition=condition,
                                         n=int(values[metric].notna().sum()), median=med, ci_low=lo, ci_high=hi))
            wide = sub.pivot(index="training_seed", columns="condition", values=metric)
            family = []
            for a, b in (("Trajectory_trained", "Plasticity_only"), ("Trajectory_trained", "Raw")):
                pair = wide[[a,b]].dropna() if a in wide and b in wide else pd.DataFrame()
                diff = pair[a].to_numpy()-pair[b].to_numpy() if len(pair) else np.array([])
                try: pv=float(wilcoxon(pair[a],pair[b],alternative="two-sided").pvalue)
                except ValueError: pv=1.0
                med,lo,hi=bootstrap_median(diff,seed=4101)
                family.append({**dict(zip(keys,group_key)),"metric":metric,"condition_a":a,"condition_b":b,
                               "n":len(diff),"median_difference":med,"ci_low":lo,"ci_high":hi,
                               "p_raw":pv,"n_positive":int(np.sum(diff>0)),
                               "holm_family":"two control contrasts within metric x train-speed x cue-speed x prefix"})
            for row, adj in zip(family, holm([x["p_raw"] for x in family])): row["p_holm"]=float(adj); test_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(out / "trajectory_accuracy_summary.csv", index=False)
    pd.DataFrame(test_rows).to_csv(out / "trajectory_accuracy_paired_tests.csv", index=False)
    # Speed-factor contrasts use paired seeds in Trajectory-trained networks.
    factor_rows=[]; speed_df=seed_df[seed_df.condition=="Trajectory_trained"]
    if manifest["experiment"] == "speed":
        for metric in METRICS:
            for fixed_name, varied_name in (("cue_speed","training_speed"),("training_speed","cue_speed")):
                for fixed, sub in speed_df.groupby([fixed_name,"prefix"]):
                    wide=sub.pivot(index="training_seed",columns=varied_name,values=metric)
                    family=[]
                    for aa,bb in (("slow","baseline"),("fast","baseline")):
                        pair=wide[[aa,bb]].dropna() if aa in wide and bb in wide else pd.DataFrame()
                        diff=pair[aa].to_numpy()-pair[bb].to_numpy() if len(pair) else np.array([])
                        try: pv=float(wilcoxon(pair[aa],pair[bb],alternative="two-sided").pvalue)
                        except ValueError: pv=1.0
                        med,lo,hi=bootstrap_median(diff,seed=5101)
                        family.append({"metric":metric,"fixed_factor":fixed_name,"fixed_level":fixed[0],"prefix":fixed[1],
                            "varied_factor":varied_name,"level_a":aa,"level_b":bb,"n":len(diff),"median_difference":med,
                            "ci_low":lo,"ci_high":hi,"p_raw":pv,"n_positive":int(np.sum(diff>0)),
                            "holm_family":f"slow/baseline and fast/baseline within {metric} x {fixed_name} x prefix"})
                    for row,adj in zip(family,holm([x["p_raw"] for x in family])): row["p_holm"]=float(adj); factor_rows.append(row)
    pd.DataFrame(factor_rows).to_csv(out / "speed_factor_paired_tests.csv",index=False)
    order_rows=[]
    if manifest["experiment"] == "order_shuffle":
        for metric in METRICS:
            for (cue,prefix),sub in speed_df.groupby(["cue_speed","prefix"]):
                wide=sub.pivot(index="training_seed",columns="training_speed",values=metric)
                pair=wide[["ordered","shuffled"]].dropna() if "ordered" in wide and "shuffled" in wide else pd.DataFrame()
                diff=pair["ordered"].to_numpy()-pair["shuffled"].to_numpy() if len(pair) else np.array([])
                try: pv=float(wilcoxon(pair["ordered"],pair["shuffled"],alternative="two-sided").pvalue)
                except ValueError: pv=1.0
                med,lo,hi=bootstrap_median(diff,seed=6101)
                order_rows.append({"metric":metric,"cue_speed":cue,"prefix":prefix,"condition_a":"ordered",
                    "condition_b":"shuffled","n":len(diff),"median_difference":med,"ci_low":lo,"ci_high":hi,
                    "p_raw":pv,"n_positive":int(np.sum(diff>0)),"holm_family":"all prespecified completion metrics for ordered-vs-shuffled"})
        if order_rows:
            for row,adj in zip(order_rows,holm([x["p_raw"] for x in order_rows])): row["p_holm"]=float(adj)
    pd.DataFrame(order_rows).to_csv(out / "order_shuffle_paired_tests.csv",index=False)
    import matplotlib.pyplot as plt
    plot = trace_df[(trace_df.prefix == prefixes[0]) & trace_df.hidden].groupby(
        ["condition","training_speed","cue_speed","time_step"], as_index=False)[["decoded_position","expected_position"]].median()
    fig, ax = plt.subplots(figsize=(8,5))
    for key, data in plot.groupby(["condition","training_speed","cue_speed"]):
        ax.plot(data.time_step, data.decoded_position, label="/".join(key), alpha=.75)
    ref = plot.groupby("time_step",as_index=False).expected_position.median(); ax.plot(ref.time_step,ref.expected_position,"k--",label="expected")
    ax.set(xlabel="cue-cycle time (simulation steps)",ylabel="decoded trajectory position"); ax.legend(fontsize=6,ncol=2); fig.tight_layout()
    fig.savefig(out / "decoded_vs_expected_position.pdf"); plt.close(fig)
    print(f"[DONE] {out}")

if __name__ == "__main__": main()
