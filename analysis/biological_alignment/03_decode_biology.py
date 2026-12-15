#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.ndimage import gaussian_filter1d
from scipy.stats import pearsonr, rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pipeline_utils import bootstrap_ci, ensure_dir, write_json


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def to_bool_mask(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask)
    return mask if mask.dtype == bool else np.isfinite(mask)


def pick_first(data: Dict[str, np.ndarray], keys: Sequence[str]) -> Tuple[np.ndarray, str]:
    for key in keys:
        if key in data:
            return np.asarray(data[key]), key
    raise KeyError(f"None of {list(keys)} found. Available keys: {sorted(data)}")


def first_valid_per_condition(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        return arr
    out = np.full(arr.shape[0], np.nan)
    for c in range(arr.shape[0]):
        idx = np.where(mask[c] & np.isfinite(arr[c]))[0]
        if len(idx):
            out[c] = arr[c, idx[0]]
    return out


def mean_valid_per_condition(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        return arr
    out = np.full(arr.shape[0], np.nan)
    for c in range(arr.shape[0]):
        idx = np.where(mask[c] & np.isfinite(arr[c]))[0]
        if len(idx):
            out[c] = np.nanmean(arr[c, idx])
    return out


def scalar_target(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        return mean_valid_per_condition(arr, mask)
    raise ValueError(f"Unexpected scalar target shape: {arr.shape}")


def build_targets(data: Dict[str, np.ndarray], mask_full: np.ndarray) -> Dict[str, Dict]:
    bx, bx_key = pick_first(data, ["ball_pos_x_TRUE"])
    by, by_key = pick_first(data, ["ball_pos_y_TRUE"])
    dx, dx_key = pick_first(data, ["ball_pos_dx_TRUE"])
    dy, dy_key = pick_first(data, ["ball_pos_dy_TRUE"])
    target, target_key = pick_first(data, ["target_y", "ball_final_y"])
    return {
        "x0y0": {
            "Y": np.column_stack(
                [first_valid_per_condition(bx, mask_full), first_valid_per_condition(by, mask_full)]
            ),
            "dims": ["x0", "y0"],
            "keys": [bx_key, by_key],
        },
        "dxdy": {
            "Y": np.column_stack(
                [mean_valid_per_condition(dx, mask_full), mean_valid_per_condition(dy, mask_full)]
            ),
            "dims": ["dx", "dy"],
            "keys": [dx_key, dy_key],
        },
        "target_y": {
            "Y": scalar_target(target, mask_full)[:, None],
            "dims": ["target_y"],
            "keys": [target_key],
        },
    }


def peak_rank_features(
    x: np.ndarray,
    mask: np.ndarray,
    *,
    smooth_sigma: float,
    tie_method: str,
) -> np.ndarray:
    c, n, _ = x.shape
    out = np.full((c, n), np.nan, dtype=np.float32)
    for condition in range(c):
        idx = np.where(mask[condition])[0]
        if len(idx) < 2:
            continue
        epoch = x[condition][:, idx].astype(np.float32, copy=False)
        if smooth_sigma > 0:
            epoch = gaussian_filter1d(epoch, sigma=smooth_sigma, axis=1, mode="nearest")
        peak_t = np.nanargmax(epoch, axis=1)
        if tie_method == "ordinal":
            order = np.argsort(peak_t, kind="mergesort")
            ranks = np.empty(n, dtype=np.float32)
            ranks[order] = np.linspace(0.0, 1.0, n, dtype=np.float32)
        else:
            ranks = rankdata(peak_t, method="average").astype(np.float32)
            ranks = (ranks - 1.0) / max(1.0, float(n - 1))
        out[condition] = ranks
    return out


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.nanstd(a[ok]) < 1e-12 or np.nanstd(b[ok]) < 1e-12:
        return np.nan
    return float(pearsonr(a[ok], b[ok]).statistic)


def make_model(alphas: np.ndarray) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=alphas)),
        ]
    )


def cross_validated_predictions(
    features: np.ndarray,
    target: np.ndarray,
    *,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    alphas: np.ndarray,
) -> Tuple[np.ndarray, List[float]]:
    y = np.asarray(target, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    good = np.all(np.isfinite(y), axis=1)
    pred = np.full_like(y, np.nan, dtype=float)
    selected_alphas: List[float] = []
    for train_all, test_all in folds:
        train = train_all[good[train_all]]
        test = test_all[good[test_all]]
        if len(train) < 5 or not len(test):
            continue
        model = make_model(alphas)
        model.fit(features[train], y[train])
        fold_pred = np.asarray(model.predict(features[test]), dtype=float)
        if fold_pred.ndim == 1:
            fold_pred = fold_pred[:, None]
        pred[test] = fold_pred
        alpha = model.named_steps["ridge"].alpha_
        selected_alphas.append(float(np.nanmedian(np.asarray(alpha))))
    return pred, selected_alphas


def metrics(y: np.ndarray, pred: np.ndarray, dims: Sequence[str]) -> Dict[str, float]:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    if pred.ndim == 1:
        pred = pred[:, None]
    out: Dict[str, float] = {}
    corrs = []
    for j, dim in enumerate(dims):
        r = safe_corr(y[:, j], pred[:, j])
        corrs.append(r)
        rmse = np.sqrt(np.nanmean((y[:, j] - pred[:, j]) ** 2))
        sd = np.nanstd(y[:, j], ddof=1)
        out[f"r_{dim}"] = r
        out[f"nrmse_{dim}"] = float(rmse / sd) if sd > 1e-12 else np.nan
    out["r_mean_dim"] = float(np.nanmean(corrs))
    return out


def bootstrap_prediction_corr(
    y: np.ndarray,
    pred: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> List[Tuple[float, float, float]]:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    if pred.ndim == 1:
        pred = pred[:, None]
    rng = np.random.default_rng(seed)
    n = y.shape[0]
    out = []
    for j in range(y.shape[1]):
        observed = safe_corr(y[:, j], pred[:, j])
        vals = np.full(n_boot, np.nan)
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            vals[b] = safe_corr(y[idx, j], pred[idx, j])
        lo, hi = np.nanpercentile(vals, [2.5, 97.5])
        out.append((observed, float(lo), float(hi)))
    return out


def one_permutation_score(
    seed: int,
    features: np.ndarray,
    target: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    alphas: np.ndarray,
    dims: Sequence[str],
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(target))
    y_perm = np.asarray(target)[perm]
    pred, _ = cross_validated_predictions(features, y_perm, folds=folds, alphas=alphas)
    m = metrics(y_perm, pred, dims)
    return np.asarray([m[f"r_{dim}"] for dim in dims] + [m["r_mean_dim"]], dtype=np.float32)


def main() -> None:
    p = argparse.ArgumentParser(description="Reproduce biological trajectory decoding from peak-firing order.")
    p.add_argument("--npz", required=True)
    p.add_argument("--bio-sequence-results", default="", help="Optional stable-unit results for sensitivity analysis")
    p.add_argument("--outdir", required=True)
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--n-perm", type=int, default=200)
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--smooth-sigma", type=float, default=0.0)
    p.add_argument("--tie-method", choices=["ordinal", "average"], default="ordinal")
    p.add_argument("--feature-units", choices=["all", "stable"], default="all")
    p.add_argument("--alpha-min", type=float, default=1e-4)
    p.add_argument("--alpha-max", type=float, default=1e4)
    p.add_argument("--n-alphas", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out = ensure_dir(args.outdir)
    data = load_npz(Path(args.npz))
    x = np.asarray(data["X"], dtype=np.float32)
    mask_vis = to_bool_mask(data["mask_vis"])
    mask_occ = to_bool_mask(data["mask_occ"])
    mask_full = to_bool_mask(data["mask_full"])
    targets = build_targets(data, mask_full)
    features = {
        "visible": peak_rank_features(x, mask_vis, smooth_sigma=args.smooth_sigma, tie_method=args.tie_method),
        "occluded": peak_rank_features(x, mask_occ, smooth_sigma=args.smooth_sigma, tie_method=args.tie_method),
    }
    if args.feature_units == "stable":
        if not args.bio_sequence_results:
            raise ValueError("--bio-sequence-results is required when --feature-units stable")
        seq = np.load(args.bio_sequence_results, allow_pickle=False)
        units = {
            "visible": np.asarray(seq["order_visible"], dtype=int),
            "occluded": np.asarray(seq["order_occluded"], dtype=int),
        }
        features = {epoch: features[epoch][:, units[epoch]] for epoch in features}

    folds = list(KFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed).split(np.arange(x.shape[0])))
    alphas = np.logspace(np.log10(args.alpha_min), np.log10(args.alpha_max), args.n_alphas)
    summary_rows: List[Dict] = []
    prediction_rows: List[Dict] = []
    null_store: Dict[str, np.ndarray] = {}

    for epoch in ["visible", "occluded"]:
        for target_name, info in targets.items():
            y = np.asarray(info["Y"], dtype=float)
            dims = list(info["dims"])
            pred, chosen = cross_validated_predictions(features[epoch], y, folds=folds, alphas=alphas)
            observed = metrics(y, pred, dims)
            cis = bootstrap_prediction_corr(y, pred, n_boot=args.n_boot, seed=args.seed + len(summary_rows) * 101)

            if args.n_perm > 0:
                seeds = [args.seed + 100000 + len(summary_rows) * 10000 + i for i in range(args.n_perm)]
                perm_scores = Parallel(n_jobs=args.n_jobs, prefer="processes")(
                    delayed(one_permutation_score)(s, features[epoch], y, folds, alphas, dims) for s in seeds
                )
                null = np.stack(perm_scores)
            else:
                null = np.empty((0, len(dims) + 1), dtype=np.float32)
            null_store[f"{epoch}_{target_name}"] = null

            for j, dim in enumerate(dims):
                obs, lo, hi = cis[j]
                null_dim = null[:, j] if len(null) else np.array([])
                p = (
                    float((np.sum(null_dim >= obs) + 1) / (len(null_dim) + 1))
                    if len(null_dim)
                    else np.nan
                )
                summary_rows.append(
                    {
                        "epoch": epoch,
                        "target": target_name,
                        "dimension": dim,
                        "pearson_r": obs,
                        "ci_low": lo,
                        "ci_high": hi,
                        "null_median": float(np.nanmedian(null_dim)) if len(null_dim) else np.nan,
                        "null_95": float(np.nanpercentile(null_dim, 95)) if len(null_dim) else np.nan,
                        "permutation_p": p,
                        "n_conditions": int(np.isfinite(y[:, j]).sum()),
                        "feature_units": args.feature_units,
                        "tie_method": args.tie_method,
                        "median_selected_alpha": float(np.nanmedian(chosen)),
                    }
                )
                for c in range(len(y)):
                    prediction_rows.append(
                        {
                            "epoch": epoch,
                            "target": target_name,
                            "dimension": dim,
                            "condition": c,
                            "true": y[c, j],
                            "predicted": pred[c, j],
                        }
                    )

            null_mean = null[:, -1] if len(null) else np.array([])
            summary_rows.append(
                {
                    "epoch": epoch,
                    "target": target_name,
                    "dimension": "mean_dim",
                    "pearson_r": observed["r_mean_dim"],
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "null_median": float(np.nanmedian(null_mean)) if len(null_mean) else np.nan,
                    "null_95": float(np.nanpercentile(null_mean, 95)) if len(null_mean) else np.nan,
                    "permutation_p": (
                        float((np.sum(null_mean >= observed["r_mean_dim"]) + 1) / (len(null_mean) + 1))
                        if len(null_mean)
                        else np.nan
                    ),
                    "n_conditions": int(np.all(np.isfinite(y), axis=1).sum()),
                    "feature_units": args.feature_units,
                    "tie_method": args.tie_method,
                    "median_selected_alpha": float(np.nanmedian(chosen)),
                }
            )
            print(f"[DECODE] {epoch} {target_name}: r_mean={observed['r_mean_dim']:.3f}", flush=True)

    pd.DataFrame(summary_rows).to_csv(out / "bio_decoding_summary.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(out / "bio_decoding_predictions.csv", index=False)
    np.savez_compressed(out / "bio_decoding_nulls.npz", **null_store)
    write_json(
        out / "bio_decoding_config.json",
        {
            "dataset": args.npz,
            "n_splits": args.n_splits,
            "n_permutations": args.n_perm,
            "feature_units": args.feature_units,
            "tie_method": args.tie_method,
            "note": (
                "Observed decoding uses the specified pipeline: per-condition peak-time ranks, "
                "five-fold held-out ridge decoding, and all preprocessing fit inside each training fold."
            ),
        },
    )
    print(f"[SAVED] {out}")


if __name__ == "__main__":
    main()
