#!/usr/bin/env python3
"""
Create canonical MentalPong DMFC dataset and minimal useful QC outputs. v2

Run:
  cd ../data/MentalPong
  python mental_pong_make_canonical_qc_v2.py \
    --dataset data/all_hand_dmfc_dataset_50ms.pkl \
    --out_dir qc_step2_canonical_v2

Canonical tensor convention:
  X: condition × neuron × time

Main choice:
  Use neural_responses_reliable/occ, because this is the 1889-neuron reliable DMFC
  population and masks/occ defines visible and occluded windows within the same
  condition/time frame.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import sys, types
import pandas.core.indexes.base as base

mod = types.ModuleType("pandas.core.indexes.numeric")
mod.Index = base.Index
mod.Int64Index = base.Index
mod.UInt64Index = base.Index
mod.Float64Index = base.Index
sys.modules["pandas.core.indexes.numeric"] = mod

BEHAVIOR_KEYS = [
    "ball_pos_x_TRUE",
    "ball_pos_y_TRUE",
    "ball_pos_dx_TRUE",
    "ball_pos_dy_TRUE",
    "ball_pos_dspeed_TRUE",
    "ball_pos_dtheta_TRUE",
    "target_y",
    "ball_final_y",
    "ball_initial_y",
    "ball_occ_start_y",
    "paddle_pos_y",
    "joy",
    "eye_v",
    "eye_h",
    "eye_dv",
    "eye_dh",
    "eye_dspeed",
    "eye_dtheta",
    "t_from_start",
    "t_from_occ",
    "t_from_end",
]

MASK_KEYS = {
    "mask_full": "start_end_pad0",
    "mask_vis": "start_occ_pad0",
    "mask_occ": "occ_end_pad0",
}


def load_pickle(path: Path) -> Dict[str, Any]:
    with path.open("rb") as f:
        return pickle.load(f)


def save_json(path: Path, obj: Any) -> None:
    def default(o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=default))


def numeric_stats(name: str, arr: np.ndarray) -> Dict[str, Any]:
    arr = np.asarray(arr)
    finite = np.isfinite(arr)
    out: Dict[str, Any] = {
        "name": name,
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "finite_frac": float(finite.mean()) if arr.size else np.nan,
        "nan_count": int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.number) else None,
    }
    if arr.size and np.issubdtype(arr.dtype, np.number) and finite.any():
        out.update(
            {
                "min": float(np.nanmin(arr)),
                "max": float(np.nanmax(arr)),
                "mean": float(np.nanmean(arr)),
                "std": float(np.nanstd(arr)),
            }
        )
    return out


def masked_mean(x: np.ndarray, mask: np.ndarray) -> float:
    vals = x[mask & np.isfinite(x)]
    return float(np.mean(vals)) if vals.size else np.nan


def first_last_valid(x: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    valid = np.flatnonzero(mask & np.isfinite(x))
    if valid.size == 0:
        return np.nan, np.nan
    return float(x[valid[0]]), float(x[valid[-1]])


def make_condition_table(beh: Dict[str, np.ndarray], masks: Dict[str, np.ndarray]) -> pd.DataFrame:
    mask_full = masks["mask_full"]
    mask_vis = masks["mask_vis"]
    mask_occ = masks["mask_occ"]

    rows = []
    n_cond = mask_full.shape[0]
    for c in range(n_cond):
        full_idx = np.flatnonzero(mask_full[c])
        vis_idx = np.flatnonzero(mask_vis[c])
        occ_idx = np.flatnonzero(mask_occ[c])

        x0, x1 = first_last_valid(beh["ball_pos_x_TRUE"][c], mask_full[c])
        y0, y1 = first_last_valid(beh["ball_pos_y_TRUE"][c], mask_full[c])

        # Direction-change proxy: if dy changes sign inside valid window, likely bounce in y.
        dy = beh["ball_pos_dy_TRUE"][c]
        dy_valid = dy[mask_full[c] & np.isfinite(dy)]
        likely_bounce = bool((dy_valid.size > 2) and (np.nanmin(dy_valid) < -1e-6) and (np.nanmax(dy_valid) > 1e-6))

        rows.append(
            {
                "condition": c,
                "n_full_bins": int(mask_full[c].sum()),
                "n_vis_bins": int(mask_vis[c].sum()),
                "n_occ_bins": int(mask_occ[c].sum()),
                "full_first_bin": int(full_idx[0]) if full_idx.size else -1,
                "full_last_bin": int(full_idx[-1]) if full_idx.size else -1,
                "vis_first_bin": int(vis_idx[0]) if vis_idx.size else -1,
                "vis_last_bin": int(vis_idx[-1]) if vis_idx.size else -1,
                "occ_first_bin": int(occ_idx[0]) if occ_idx.size else -1,
                "occ_last_bin": int(occ_idx[-1]) if occ_idx.size else -1,
                "initial_x": x0,
                "initial_y": y0,
                "final_x": x1,
                "final_y": y1,
                "target_y": masked_mean(beh["target_y"][c], mask_full[c]),
                "mean_dx_full": masked_mean(beh["ball_pos_dx_TRUE"][c], mask_full[c]),
                "mean_dy_full": masked_mean(beh["ball_pos_dy_TRUE"][c], mask_full[c]),
                "mean_speed_full": masked_mean(beh["ball_pos_dspeed_TRUE"][c], mask_full[c]),
                "mean_paddle_y_occ": masked_mean(beh["paddle_pos_y"][c], mask_occ[c]),
                "likely_y_bounce": likely_bounce,
            }
        )
    return pd.DataFrame(rows)


def plot_mask_summary(masks: Dict[str, np.ndarray], out_dir: Path) -> None:
    mask_full = masks["mask_full"]
    mask_vis = masks["mask_vis"]
    mask_occ = masks["mask_occ"]

    code = np.zeros(mask_full.shape, dtype=float)
    code[mask_full] = 1
    code[mask_vis] = 2
    code[mask_occ] = 3

    plt.figure(figsize=(10, 5))
    plt.imshow(code, aspect="auto", interpolation="nearest")
    plt.xlabel("Time bin (50 ms)")
    plt.ylabel("Condition")
    plt.title("Valid windows: 2=start→occlusion, 3=occlusion→end")
    plt.colorbar(label="mask code")
    plt.tight_layout()
    plt.savefig(out_dir / "qc01_masks_condition_time.png", dpi=180)
    plt.close()

def plot_trajectories(beh: Dict[str, np.ndarray], masks: Dict[str, np.ndarray], out_dir: Path) -> None:
    bx = beh["ball_pos_x_TRUE"]
    by = beh["ball_pos_y_TRUE"]
    mask_vis = masks["mask_vis"]
    mask_occ = masks["mask_occ"]

    plt.figure(figsize=(7, 7))
    for c in range(bx.shape[0]):
        plt.plot(bx[c, mask_vis[c]], by[c, mask_vis[c]], color="tab:blue", alpha=0.45, linewidth=1.2)
        plt.plot(bx[c, mask_occ[c]], by[c, mask_occ[c]], color="tab:red", alpha=0.45, linewidth=1.2)
    plt.xlabel("Ball x TRUE")
    plt.ylabel("Ball y TRUE")
    plt.title("Ball trajectories: visible blue, occluded red")
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(out_dir / "qc02_ball_trajectories_vis_blue_occ_red.png", dpi=180)
    plt.close()


def plot_neural_summary(X: np.ndarray, masks: Dict[str, np.ndarray], out_dir: Path) -> None:
    mask_full = masks["mask_full"]
    X_valid = np.where(mask_full[:, None, :], X, np.nan)

    neuron_mean = np.nanmean(X_valid, axis=(0, 2))
    neuron_std = np.nanstd(X_valid, axis=(0, 2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(neuron_mean, bins=80)
    axes[0].set_xlabel("Mean response per neuron")
    axes[0].set_ylabel("Neuron count")
    axes[0].set_title("Neuron mean response")

    axes[1].scatter(neuron_mean, neuron_std, s=5, alpha=0.45)
    axes[1].set_xlabel("Neuron mean response")
    axes[1].set_ylabel("Neuron std")
    axes[1].set_title("Mean vs variability")

    plt.tight_layout()
    plt.savefig(out_dir / "qc03_neural_response_distribution.png", dpi=180)
    plt.close()

    # Save per-neuron stats for filtering decisions.
    pd.DataFrame(
        {
            "neuron": np.arange(X.shape[1]),
            "mean_response_masked_full": neuron_mean,
            "std_response_masked_full": neuron_std,
        }
    ).to_csv(out_dir / "neuron_response_stats.csv", index=False)


def plot_behavior_timecourses(beh: Dict[str, np.ndarray], masks: Dict[str, np.ndarray], out_dir: Path) -> None:
    # Useful check: x should generally advance, t_from_occ crosses 0 at occlusion.
    mask_full = masks["mask_full"]
    t_occ = beh["t_from_occ"]
    bx = beh["ball_pos_x_TRUE"]
    by = beh["ball_pos_y_TRUE"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for c in range(bx.shape[0]):
        m = mask_full[c]
        axes[0].plot(t_occ[c, m], bx[c, m], alpha=0.35, linewidth=1)
        axes[1].plot(t_occ[c, m], by[c, m], alpha=0.35, linewidth=1)
    axes[0].axvline(0, linestyle="--", color="black", linewidth=1)
    axes[1].axvline(0, linestyle="--", color="black", linewidth=1)
    axes[0].set_xlabel("Time from occlusion (bins)")
    axes[1].set_xlabel("Time from occlusion (bins)")
    axes[0].set_ylabel("Ball x TRUE")
    axes[1].set_ylabel("Ball y TRUE")
    axes[0].set_title("x trajectory aligned to occlusion")
    axes[1].set_title("y trajectory aligned to occlusion")
    plt.tight_layout()
    plt.savefig(out_dir / "qc04_behavior_timecourses_aligned_to_occlusion.png", dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/all_hand_dmfc_dataset_50ms.pkl"))
    parser.add_argument("--out_dir", type=Path, default=Path("prep"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    D = load_pickle(args.dataset)

    X_nct = np.asarray(D["neural_responses_reliable"]["occ"], dtype=float)
    X = np.transpose(X_nct, (1, 0, 2))  # condition × neuron × time

    beh_src = D["behavioral_responses"]["occ"]
    mask_src = D["masks"]["occ"]

    beh: Dict[str, np.ndarray] = {}
    for key in BEHAVIOR_KEYS:
        if key in beh_src:
            beh[key] = np.asarray(beh_src[key], dtype=float)
        else:
            print(f"[WARN] missing behavior key: {key}")

    masks: Dict[str, np.ndarray] = {}
    for out_key, src_key in MASK_KEYS.items():
        if src_key not in mask_src:
            raise KeyError(f"Missing masks/occ/{src_key}")
        # Correct logic: original masks contain finite values where valid and NaN where invalid.
        masks[out_key] = np.isfinite(np.asarray(mask_src[src_key], dtype=float))

    if X.shape[0] != masks["mask_full"].shape[0] or X.shape[2] != masks["mask_full"].shape[1]:
        raise ValueError(f"X shape {X.shape} incompatible with mask shape {masks['mask_full'].shape}")

    # Save canonical dataset.
    payload: Dict[str, np.ndarray] = {"X": X}
    payload.update(beh)
    payload.update(masks)
    npz_path = args.out_dir / "mental_pong_canonical_all_hand_occ_reliable.npz"
    np.savez_compressed(npz_path, **payload)

    # Tables.
    condition_table = make_condition_table(beh, masks)
    condition_table.to_csv(args.out_dir / "condition_table.csv", index=False)

    summary_rows = [numeric_stats("X", X)]
    for k, v in masks.items():
        summary_rows.append(
            {
                "name": k,
                "shape": list(v.shape),
                "dtype": str(v.dtype),
                "finite_frac": 1.0,
                "nan_count": 0,
                "min": int(v.min()),
                "max": int(v.max()),
                "mean": float(v.mean()),
                "std": float(v.std()),
            }
        )
    for k in ["ball_pos_x_TRUE", "ball_pos_y_TRUE", "ball_pos_dx_TRUE", "ball_pos_dy_TRUE", "target_y", "t_from_occ"]:
        if k in beh:
            summary_rows.append(numeric_stats(k, beh[k]))
    pd.DataFrame(summary_rows).to_csv(args.out_dir / "canonical_summary_stats.csv", index=False)

    metadata = {
        "dataset": str(args.dataset),
        "neural_source": "neural_responses_reliable/occ",
        "canonical_axis_order": "condition × neuron × time",
        "bin_ms": 50,
        "X_shape": list(X.shape),
        "n_conditions": int(X.shape[0]),
        "n_neurons": int(X.shape[1]),
        "n_time_bins": int(X.shape[2]),
        "saved_npz": str(npz_path),
        "important_usage_note": "Always apply mask_full/mask_vis/mask_occ explicitly; neural X itself is not NaN-padded according to task-valid windows.",
    }
    save_json(args.out_dir / "canonical_metadata.json", metadata)

    # Minimal useful QC plots only.
    plot_mask_summary(masks, args.out_dir)
    plot_trajectories(beh, masks, args.out_dir)
    plot_neural_summary(X, masks, args.out_dir)
    plot_behavior_timecourses(beh, masks, args.out_dir)

    print("\nCreated canonical dataset and QC v2 outputs.")
    print(json.dumps(metadata, indent=2))
    print("\nCondition table head:")
    print(condition_table.head(12).to_string(index=False))
    print("\nSaved files:")
    for p in sorted(args.out_dir.iterdir()):
        print(p)


if __name__ == "__main__":
    main()