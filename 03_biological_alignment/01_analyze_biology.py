#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from peak_order_core import (
    analyze_phase,
    compare_orders,
    condition_kendall_scores,
    mean_condition_kendall_fast,
    plot_k_curve,
    zscore_by_unit,
)
from pipeline_utils import (
    bootstrap_ci,
    condition_similarity_matrix,
    cross_validated_epoch_transfer,
    ensure_dir,
    finite_offdiag,
    paired_signflip_p,
    row_normalize,
    select_example_index,
    write_json,
)


def to_bool_mask(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask)
    return mask if mask.dtype == bool else np.isfinite(mask)


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def epoch_summary(name: str, result: Dict) -> Dict:
    return {
        "epoch": name,
        "n_candidates": int(len(result.get("candidates", []))),
        "k_selected": int(result.get("k_selected", 0)),
        "k_best": int(result.get("k_best", 0)),
        "selected_cv_tau": float(result.get("selected_cv_tau", np.nan)),
        "split_half_tau_median": float(result.get("split_tau_median", np.nan)),
        "mean_condition_order_fit": float(result.get("mean_score", np.nan)),
        "order_shuffle_p": float(result.get("p_order", np.nan)),
        "passed_tau_threshold": bool(result.get("passed_tau_threshold", False)),
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description="Analyze MentalPong visible and occluded peak-firing order."
    )
    p.add_argument("--npz", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--n-perm", type=int, default=2000)
    p.add_argument("--min-valid-frac", type=float, default=0.95)
    p.add_argument("--tau-threshold", type=float, default=0.8)
    p.add_argument("--k-min", type=int, default=50)
    p.add_argument("--k-step", type=int, default=10)
    p.add_argument("--max-k", type=int, default=500)
    p.add_argument("--n-splits", type=int, default=200)
    p.add_argument("--n-shuffle", type=int, default=1000)
    p.add_argument("--smooth-sigma", type=float, default=0.0)
    p.add_argument("--edge-exclude-bins", type=int, default=0)
    p.add_argument("--min-peak-value", type=float, default=-1e30)
    p.add_argument("--example-mode", choices=["median", "strongest"], default="median")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out = ensure_dir(args.outdir)
    data = load_npz(Path(args.npz))
    for key in ["X", "mask_vis", "mask_occ"]:
        if key not in data:
            raise KeyError(f"Missing {key} from {args.npz}")
    x = np.asarray(data["X"], dtype=np.float32)
    vis_mask = to_bool_mask(data["mask_vis"])
    occ_mask = to_bool_mask(data["mask_occ"])
    if x.ndim != 3:
        raise ValueError(f"X must be conditions x neurons x time, got {x.shape}")
    if vis_mask.shape != (x.shape[0], x.shape[2]) or occ_mask.shape != (x.shape[0], x.shape[2]):
        raise ValueError("Mask shapes do not match X")

    common = dict(
        alpha=args.alpha,
        n_perm=args.n_perm,
        min_valid_frac=args.min_valid_frac,
        use_fdr=True,
        smooth_sigma=args.smooth_sigma,
        edge_exclude_bins=args.edge_exclude_bins,
        min_peak_count=args.min_peak_value,
        k_min=args.k_min,
        k_step=args.k_step,
        max_k=args.max_k,
        tau_threshold=args.tau_threshold,
        n_splits=args.n_splits,
        n_shuffle=args.n_shuffle,
    )
    visible = analyze_phase(
        x,
        vis_mask,
        phase_name="visible",
        seed=args.seed,
        **common,
    )
    occluded = analyze_phase(
        x,
        occ_mask,
        phase_name="occluded",
        seed=args.seed + 10000,
        **common,
    )
    if not visible.get("ok", False) or not occluded.get("ok", False):
        raise RuntimeError(
            f"Sequence detection failed: visible={visible.get('reason')} occluded={occluded.get('reason')}"
        )

    order_tau, common_units = compare_orders(visible["order"], occluded["order"], x.shape[1])
    union = np.union1d(visible["order"], occluded["order"])
    jaccard = float(len(common_units) / len(union)) if len(union) else np.nan
    visible_on_occluded = mean_condition_kendall_fast(occluded["peak_tau"], visible["order"])
    occluded_on_visible = mean_condition_kendall_fast(visible["peak_tau"], occluded["order"])

    # Held-out same-epoch and cross-epoch transfer. This uses the same fixed-unit
    # convention of the fixed-unit split-half analysis, but re-estimates the source
    # order on the training half in every split.
    transfer = cross_validated_epoch_transfer(
        visible["ranks"],
        visible["peak_tau"],
        visible["order"],
        occluded["ranks"],
        occluded["peak_tau"],
        occluded["order"],
        n_splits=args.n_splits,
        seed=args.seed + 20000,
    )
    transfer["source_epoch"] = transfer["source_epoch"].replace({"a": "visible", "b": "occluded"})
    transfer.to_csv(out / "bio_cross_epoch_transfer_splits.csv", index=False)

    transfer_summary = []
    for epoch, g in transfer.groupby("source_epoch"):
        diff = g["specificity"].to_numpy(float)
        center, lo, hi = bootstrap_ci(diff, n_boot=10000, seed=args.seed + 3)
        transfer_summary.append(
            {
                "source_epoch": epoch,
                "median_same_epoch_tau": float(np.nanmedian(g["same_epoch_tau"])),
                "median_cross_epoch_tau": float(np.nanmedian(g["cross_epoch_tau"])),
                "median_specificity": center,
                "specificity_ci_low": lo,
                "specificity_ci_high": hi,
                # Splits are a resampling distribution, not independent biological samples.
                "descriptive_fraction_positive": float(np.mean(diff[np.isfinite(diff)] > 0)),
            }
        )
    pd.DataFrame(transfer_summary).to_csv(out / "bio_cross_epoch_transfer_summary.csv", index=False)

    sim_vis = condition_similarity_matrix(visible["ranks"], visible["order"])
    sim_occ = condition_similarity_matrix(occluded["ranks"], occluded["order"])

    # Representative condition: median joint fit by default. This affects only the
    # activity heatmap, never any numerical result.
    joint_scores = np.nanmean(
        np.column_stack(
            [
                condition_kendall_scores(visible["peak_tau"], visible["order"]),
                condition_kendall_scores(occluded["peak_tau"], occluded["order"]),
            ]
        ),
        axis=1,
    )
    example_condition = select_example_index(joint_scores, args.example_mode)
    x_plot = zscore_by_unit(x)
    vis_bins = np.where(vis_mask[example_condition])[0]
    occ_bins = np.where(occ_mask[example_condition])[0]
    example_vis = row_normalize(x_plot[example_condition][visible["order"]][:, vis_bins])
    example_occ = row_normalize(x_plot[example_condition][occluded["order"]][:, occ_bins])

    np.savez_compressed(
        out / "bio_peak_order_results.npz",
        order_visible=visible["order"].astype(np.int32),
        order_occluded=occluded["order"].astype(np.int32),
        peak_tau_visible=visible["peak_tau"].astype(np.float32),
        peak_tau_occluded=occluded["peak_tau"].astype(np.float32),
        ranks_visible=visible["ranks"].astype(np.float32),
        ranks_occluded=occluded["ranks"].astype(np.float32),
        split_taus_visible=visible["split_taus"].astype(np.float32),
        split_taus_occluded=occluded["split_taus"].astype(np.float32),
        transfer_source=transfer["source_epoch"].to_numpy(dtype="U16"),
        transfer_split=transfer["split"].to_numpy(np.int32),
        transfer_same=transfer["same_epoch_tau"].to_numpy(np.float32),
        transfer_cross=transfer["cross_epoch_tau"].to_numpy(np.float32),
        similarity_visible=sim_vis,
        similarity_occluded=sim_occ,
        example_condition=np.array(example_condition, dtype=np.int32),
        example_visible=example_vis,
        example_occluded=example_occ,
        visible_k_grid=visible["k_grid"],
        visible_mean_tau=visible["mean_tau"],
        visible_sem_tau=visible["sem_tau"],
        occluded_k_grid=occluded["k_grid"],
        occluded_mean_tau=occluded["mean_tau"],
        occluded_sem_tau=occluded["sem_tau"],
    )

    summary_rows = [epoch_summary("visible", visible), epoch_summary("occluded", occluded)]
    pd.DataFrame(summary_rows).to_csv(out / "bio_reliability_summary.csv", index=False)
    summary = {
        "dataset": str(Path(args.npz)),
        "shape": list(x.shape),
        "visible": summary_rows[0],
        "occluded": summary_rows[1],
        "visible_occluded_common_unit_tau": float(order_tau),
        "visible_occluded_jaccard": jaccard,
        "n_common_units": int(len(common_units)),
        "visible_order_on_occluded_tau_full_data": float(visible_on_occluded),
        "occluded_order_on_visible_tau_full_data": float(occluded_on_visible),
        "visible_condition_similarity_median_offdiag": float(np.nanmedian(finite_offdiag(sim_vis))),
        "occluded_condition_similarity_median_offdiag": float(np.nanmedian(finite_offdiag(sim_occ))),
        "example_condition_zero_based": int(example_condition),
        "fixed_unit_split_half_note": (
            "Unit identities are selected on the full dataset, following the fixed-unit analysis; "
            "orders are independently estimated from random condition halves."
        ),
    }
    write_json(out / "bio_summary.json", summary)

    plot_k_curve(visible, out_png=out / "bio_visible_k_curve.png", title="Biological visible K selection")
    plot_k_curve(occluded, out_png=out / "bio_occluded_k_curve.png", title="Biological occluded K selection")

    print("[BIO] visible split-half median:", summary_rows[0]["split_half_tau_median"])
    print("[BIO] occluded split-half median:", summary_rows[1]["split_half_tau_median"])
    print("[BIO] visible order on occluded:", visible_on_occluded)
    print("[BIO] occluded order on visible:", occluded_on_visible)
    print(f"[SAVED] {out}")


if __name__ == "__main__":
    main()
