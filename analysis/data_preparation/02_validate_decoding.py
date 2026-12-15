#!/usr/bin/env python3
"""
Stage 2 decoder-only reproduction for MentalPong DMFC.

Goal:
  Use the first K FactorAnalysis dimensions to decode ball x/y with
  condition-held-out cross-validation.

Run from:
  ../data/MentalPong

Example:
  python stage2_fa_decode_rsa.py \
    --npz prep/mental_pong_canonical_all_hand_occ_reliable.npz \
    --out_dir stage2_decoder_fa50 \
    --n_factors 50

Outputs only:
  - decoder_xy_faK.png
  - decoder_metrics_faK.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import FactorAnalysis
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


def build_samples(data: dict, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build sample-level matrix.

    Returns:
      Xs: samples × neurons
      Y:  samples × 2 = [ball_x, ball_y]
      groups: condition index for GroupKFold
      epoch_code: 1 visible, 2 occluded, 0 other-valid
    """
    X = data["X"]  # condition × neuron × time
    bx = data["ball_pos_x_TRUE"]
    by = data["ball_pos_y_TRUE"]
    mask_vis = data["mask_vis"].astype(bool)
    mask_occ = data["mask_occ"].astype(bool)

    Xs, Ys, groups, epoch = [], [], [], []
    for c in range(X.shape[0]):
        valid_t = np.where(mask[c])[0]
        if valid_t.size == 0:
            continue

        Xs.append(X[c][:, valid_t].T)  # time × neurons
        Ys.append(np.column_stack([bx[c, valid_t], by[c, valid_t]]))
        groups.append(np.full(valid_t.size, c, dtype=int))

        ep = np.zeros(valid_t.size, dtype=int)
        ep[mask_vis[c, valid_t]] = 1
        ep[mask_occ[c, valid_t]] = 2
        epoch.append(ep)

    return (
        np.concatenate(Xs, axis=0),
        np.concatenate(Ys, axis=0),
        np.concatenate(groups, axis=0),
        np.concatenate(epoch, axis=0),
    )


def condition_heldout_fa_decoder(
    Xs: np.ndarray,
    Y: np.ndarray,
    groups: np.ndarray,
    n_factors: int,
    random_state: int,
) -> np.ndarray:
    """Fit FA on training conditions only, then ridge decode x/y on held-out conditions."""
    pred = np.full_like(Y, np.nan, dtype=float)
    alphas = np.logspace(-2, 6, 17)
    cv = GroupKFold(n_splits=5)

    for fold, (tr, te) in enumerate(cv.split(Xs, Y, groups=groups), start=1):
        scaler = StandardScaler(with_mean=True, with_std=True)
        Xtr = scaler.fit_transform(Xs[tr])
        Xte = scaler.transform(Xs[te])

        fa = FactorAnalysis(n_components=n_factors, random_state=random_state + fold)
        Ztr = fa.fit_transform(Xtr)
        Zte = fa.transform(Xte)

        reg = RidgeCV(alphas=alphas)
        reg.fit(Ztr, Y[tr])
        pred[te] = reg.predict(Zte)

        print(f"fold {fold}: held-out conditions={np.unique(groups[te]).tolist()}, alpha={reg.alpha_}")

    return pred


def compute_metrics(Y: np.ndarray, pred: np.ndarray, epoch_code: np.ndarray) -> dict:
    """Compute full, visible, and occluded decoder metrics."""
    out = {}
    for name, idx in {
        "full": np.ones(len(Y), dtype=bool),
        "visible": epoch_code == 1,
        "occluded": epoch_code == 2,
    }.items():
        out[name] = {
            "n_samples": int(idx.sum()),
            "r2_x": float(r2_score(Y[idx, 0], pred[idx, 0])),
            "r2_y": float(r2_score(Y[idx, 1], pred[idx, 1])),
            "mae_x": float(mean_absolute_error(Y[idx, 0], pred[idx, 0])),
            "mae_y": float(mean_absolute_error(Y[idx, 1], pred[idx, 1])),
        }
    return out


def plot_decoder(Y, pred, epoch_code, metrics, out_path, n_factors):
    is_vis = epoch_code == 1
    is_occ = epoch_code == 2
    is_other = ~(is_vis | is_occ)

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    plt.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.98, wspace=0.18)
    labels = ["x", "y"]

    for j, ax in enumerate(axes):
        if is_other.any():
            ax.scatter(Y[is_other, j], pred[is_other, j], s=7, alpha=0.25, color="gray", label="other valid")
        ax.scatter(Y[is_vis, j], pred[is_vis, j], s=7, alpha=0.40, color="tab:blue", label="visible: start→occlusion")
        ax.scatter(Y[is_occ, j], pred[is_occ, j], s=7, alpha=0.40, color="tab:red", label="occluded: occlusion→end")

        lo = min(np.nanmin(Y[:, j]), np.nanmin(pred[:, j]))
        hi = max(np.nanmax(Y[:, j]), np.nanmax(pred[:, j]))
        pad = 0.05 * (hi - lo)
        lo -= pad
        hi += pad

        ax.plot(
            [lo, hi],
            [lo, hi],
            "k--",
            linewidth=1.2,
            label="identity",
        )

        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)

        ax.set_xlabel(f"True ball {labels[j]}", fontsize=14)
        ax.set_ylabel(f"Predicted ball {labels[j]}", fontsize=14)

        metric_text = (
            f"Full: R²={metrics['full'][f'r2_{labels[j]}']:.3f}, "
            f"MAE={metrics['full'][f'mae_{labels[j]}']:.3f}\n"
            f"Visible: R²={metrics['visible'][f'r2_{labels[j]}']:.3f}, "
            f"MAE={metrics['visible'][f'mae_{labels[j]}']:.3f}\n"
            f"Occluded: R²={metrics['occluded'][f'r2_{labels[j]}']:.3f}, "
            f"MAE={metrics['occluded'][f'mae_{labels[j]}']:.3f}"
        )

        ax.text(0.03, 0.97, metric_text, transform=ax.transAxes, va="top", ha="left", fontsize=10,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "0.7"})
        ax.tick_params(labelsize=12)

    handles, labels_unique = axes[0].get_legend_handles_labels()

    fig.legend(handles, labels_unique, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=4, frameon=True, fontsize=12)
    fig.suptitle("FA decoder: true vs predicted ball position", fontsize=18, y=0.97)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

def save_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", type=Path, default=Path("prep/mental_pong_canonical_all_hand_occ_reliable.npz"))
    parser.add_argument("--out_dir", type=Path, default=Path("stage2_decoder_fa50"))
    parser.add_argument("--n_factors", type=int, default=50)
    parser.add_argument("--random_state", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = dict(np.load(args.npz, allow_pickle=True))

    Xs, Y, groups, epoch_code = build_samples(data, data["mask_full"].astype(bool))
    print("Xs samples × neurons:", Xs.shape)
    print("Y samples × 2:", Y.shape)
    print("n conditions:", np.unique(groups).size)
    print("visible samples:", int((epoch_code == 1).sum()))
    print("occluded samples:", int((epoch_code == 2).sum()))

    pred = condition_heldout_fa_decoder(
        Xs=Xs,
        Y=Y,
        groups=groups,
        n_factors=args.n_factors,
        random_state=args.random_state,
    )
    metrics = compute_metrics(Y, pred, epoch_code)

    results = {
        "npz": str(args.npz),
        "n_factors": args.n_factors,
        "cv": "GroupKFold over condition IDs; FA/scaler fit only on training conditions in each fold",
        "metrics": metrics,
    }

    fig_path = args.out_dir / f"decoder_xy_fa{args.n_factors}.png"
    json_path = args.out_dir / f"decoder_metrics_fa{args.n_factors}.json"
    plot_decoder(Y, pred, epoch_code, metrics, fig_path, args.n_factors)
    save_json(json_path, results)

    print(json.dumps(results, indent=2, ensure_ascii=False))
    print("Saved:", fig_path)
    print("Saved:", json_path)


if __name__ == "__main__":
    main()