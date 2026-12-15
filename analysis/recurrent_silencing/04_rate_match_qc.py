#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from control_analysis_utils import (
    cue_on_spike_signature,
    epoch_rates,
    load_summary,
    parse_ints,
    spike_signature_jaccard,
)


def paths(root: Path, seed: int, condition: str, prefix: int, replay: int):
    directory = root / f"Seed{seed}" / condition / "control_data"
    suffix = f"_prefix{prefix}_rp{replay}"
    return directory / f"summary{suffix}.pt", directory / f"Spikes{suffix}.bin"


def verify_pair_metadata(intact_summary: Path, silenced_summary: Path) -> None:
    a = load_summary(intact_summary)
    b = load_summary(silenced_summary)
    ca, cb = dict(a["config"]), dict(b["config"])
    for key in ("random_seed", "input_cycle", "steps", "stable_since", "cue_offset_steps", "visible_prefix_segments"):
        if ca.get(key) != cb.get(key):
            raise RuntimeError(f"paired metadata differs for {key}: {ca.get(key)} != {cb.get(key)}")
    if Path(str(ca.get("init_weights"))).resolve() != Path(str(cb.get("init_weights"))).resolve():
        raise RuntimeError("paired trials do not use the same full trained weight matrix")


def main() -> None:
    parser = argparse.ArgumentParser(description="QC per-network stochastic-drive post-offset control")
    parser.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2] / "results"))
    parser.add_argument("--outdir", default=str(Path(__file__).resolve().parents[2] / "results/post_offset_silencing_v3"))
    parser.add_argument("--seeds", default="0-49")
    parser.add_argument("--prefix", type=int, default=2)
    parser.add_argument("--formal-replays", default="10000-10004")
    parser.add_argument("--conditions", default="Trajectory_trained_postoffset_intact_v3,Trajectory_trained_postoffset_silenced_v3")
    parser.add_argument("--formal-tolerance", type=float, default=0.15)
    args = parser.parse_args()

    root = Path(args.results_root)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    conditions = [x.strip() for x in args.conditions.split(",") if x.strip()]
    if len(conditions) != 2:
        raise ValueError("exactly two conditions required")

    rows: List[Dict] = []
    for seed in parse_ints(args.seeds):
        for replay in parse_ints(args.formal_replays):
            s0, z0 = paths(root, seed, conditions[0], args.prefix, replay)
            s1, z1 = paths(root, seed, conditions[1], args.prefix, replay)
            if not all(path.exists() for path in (s0, z0, s1, z1)):
                raise FileNotFoundError(f"missing formal pair Seed{seed} rp{replay}")
            verify_pair_metadata(s0, s1)
            r0 = epoch_rates(s0, z0)
            r1 = epoch_rates(s1, z1)
            sig0 = cue_on_spike_signature(s0, z0)
            sig1 = cue_on_spike_signature(s1, z1)
            row: Dict = {
                "training_seed": seed,
                "prefix": args.prefix,
                "replay_seed": replay,
                "cue_on_spikes_identical": bool(np.array_equal(sig0, sig1)),
                "cue_on_spike_jaccard": spike_signature_jaccard(sig0, sig1),
                "cue_on_spike_count_intact": len(sig0),
                "cue_on_spike_count_silenced": len(sig1),
            }
            for metric, value in r0.items():
                row[f"intact_{metric}"] = value
            for metric, value in r1.items():
                row[f"silenced_{metric}"] = value
            rows.append(row)

    trial = pd.DataFrame(rows)
    trial.to_csv(out / "rate_match_qc_by_trial.csv", index=False)
    seed_df = trial.groupby("training_seed", as_index=False).mean(numeric_only=True)
    for epoch in ("cue_on", "cue_off"):
        for cell in ("e", "i"):
            intact = seed_df[f"intact_{epoch}_{cell}_rate"].to_numpy(float)
            silenced = seed_df[f"silenced_{epoch}_{cell}_rate"].to_numpy(float)
            seed_df[f"{epoch}_{cell}_ratio"] = silenced / np.maximum(intact, 1e-9)
            seed_df[f"{epoch}_{cell}_relative_error"] = seed_df[f"{epoch}_{cell}_ratio"] - 1.0
    seed_df["formal_rate_match_pass"] = (
        seed_df["cue_off_e_relative_error"].abs().le(args.formal_tolerance)
        & seed_df["cue_off_i_relative_error"].abs().le(args.formal_tolerance)
    )
    seed_df.to_csv(out / "rate_match_qc_by_seed.csv", index=False)

    summary_rows = []
    for epoch in ("cue_on", "cue_off"):
        for cell in ("e", "i"):
            ratio = seed_df[f"{epoch}_{cell}_ratio"].to_numpy(float)
            summary_rows.append({
                "metric": f"{epoch}_{cell}_rate",
                "n": len(ratio),
                "median_silenced_over_intact": float(np.median(ratio)),
                "median_absolute_relative_error": float(np.median(np.abs(ratio - 1.0))),
                "p05": float(np.percentile(ratio, 5)),
                "p95": float(np.percentile(ratio, 95)),
                "fraction_within_10pct": float(np.mean(np.abs(ratio - 1.0) <= 0.10)),
                "fraction_within_15pct": float(np.mean(np.abs(ratio - 1.0) <= 0.15)),
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "rate_match_qc_summary.csv", index=False)
    pd.DataFrame([{
        "n_pairs": len(trial),
        "cue_on_jaccard_min": float(trial["cue_on_spike_jaccard"].min()),
        "cue_on_jaccard_median": float(trial["cue_on_spike_jaccard"].median()),
        "cue_on_exact_identity_fraction": float(trial["cue_on_spikes_identical"].mean()),
        "formal_seed_match_fraction": float(seed_df["formal_rate_match_pass"].mean()),
    }]).to_csv(out / "control_pairing_summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), constrained_layout=True)
    specs = [
        ("cue_on_e_rate", "Cue-on E rate\n(pre-intervention QC)"),
        ("cue_off_e_rate", "Cue-off E rate matching"),
        ("cue_off_i_rate", "Cue-off I rate matching"),
    ]
    for ax, (metric, title) in zip(axes, specs):
        x = seed_df[f"intact_{metric}"].to_numpy(float)
        y = seed_df[f"silenced_{metric}"].to_numpy(float)
        ax.scatter(x, y, s=25, alpha=0.65)
        lo = float(min(np.nanmin(x), np.nanmin(y)))
        hi = float(max(np.nanmax(x), np.nanmax(y)))
        pad = max((hi - lo) * 0.05, 0.05)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--", linewidth=1)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("Intact rate (Hz)")
        ax.set_ylabel("Silenced + stochastic-drive rate (Hz)")
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "figS_rate_match_qc_v3.pdf", bbox_inches="tight")
    fig.savefig(out / "figS_rate_match_qc_v3.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    print(summary.to_string(index=False), flush=True)
    print(
        f"[QC] formal per-seed E/I match within {args.formal_tolerance:.0%}: "
        f"{seed_df['formal_rate_match_pass'].mean():.3f}; "
        f"cue-on Jaccard median={trial['cue_on_spike_jaccard'].median():.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
