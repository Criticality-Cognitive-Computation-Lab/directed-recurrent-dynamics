#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from peak_order_core import (
    compare_orders,
    mean_condition_kendall_fast,
    order_from_train_ranks,
)

SPIKE_DTYPE = np.dtype([("step", "u4"), ("neuron_id", "u4")])


def parse_int_list(raw: str) -> List[int]:
    values: List[int] = []
    for token in str(raw).split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            a, b = token.split("-", 1)
            start, stop = int(a), int(b)
            step = 1 if stop >= start else -1
            values.extend(range(start, stop + step, step))
        else:
            values.append(int(token))
    return list(dict.fromkeys(values))


def parse_str_list(raw: str) -> List[str]:
    return [x.strip() for x in str(raw).split(",") if x.strip()]


def ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path: Path | str, obj: Dict) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def load_json(path: Path | str) -> Dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_torch_load(path: Path):
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def current_network_dir(root: Path, seed: int, condition: str) -> Path:
    return root / f"Seed{int(seed)}" / str(condition)


def network_dir(
    root: Path,
    seed: int,
    condition: str,
    *,
    layout: str = "current",
    exp_name: str = "",
) -> Path:
    if layout != "current":
        raise ValueError("This final pipeline supports only the current Seed{seed}/{condition} layout")
    return current_network_dir(root, seed, condition)


def replay_dir(
    root: Path,
    seed: int,
    condition: str,
    *,
    layout: str = "current",
    exp_name: str = "",
    replay_subdir: str = "decoder_data",
) -> Path:
    base = network_dir(root, seed, condition, layout=layout, exp_name=exp_name)
    return base / replay_subdir if replay_subdir else base


def replay_paths(replay_root: Path, prefix: int, replay_seed: int) -> Dict[str, Path]:
    suffix = f"_prefix{int(prefix)}_rp{int(replay_seed)}"
    return {
        "suffix": suffix,
        "spikes": replay_root / f"Spikes{suffix}.bin",
        "summary": replay_root / f"summary{suffix}.pt",
    }


def discover_replay_seeds(replay_root: Path, prefix: int) -> List[int]:
    pattern = re.compile(rf"^Spikes_prefix{int(prefix)}_rp(-?\d+)\.bin$")
    out: List[int] = []
    for p in replay_root.glob(f"Spikes_prefix{int(prefix)}_rp*.bin"):
        m = pattern.match(p.name)
        if m:
            summary = replay_root / f"summary_prefix{int(prefix)}_rp{m.group(1)}.pt"
            if summary.exists():
                out.append(int(m.group(1)))
    return sorted(set(out))


def load_summary_config(path: Path) -> Dict:
    obj = safe_torch_load(path)
    if not isinstance(obj, dict) or "config" not in obj:
        raise KeyError(f"Missing config in {path}")
    return dict(obj["config"])


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 10000,
    ci: float = 95.0,
    seed: int = 0,
    statistic: str = "median",
) -> Tuple[float, float, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan, np.nan
    func = np.nanmedian if statistic == "median" else np.nanmean
    center = float(func(x))
    if len(x) == 1:
        return center, center, center
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(int(n_boot), len(x)))
    boot = func(x[idx], axis=1)
    alpha = (100.0 - ci) / 2.0
    lo, hi = np.nanpercentile(boot, [alpha, 100.0 - alpha])
    return center, float(lo), float(hi)


def paired_signflip_p(
    differences: Sequence[float],
    *,
    n_perm: int = 100000,
    alternative: str = "greater",
    seed: int = 0,
) -> float:
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    if not len(d):
        return np.nan
    observed = float(np.mean(d))
    if len(d) <= 20:
        # Exact enumeration is cheap and deterministic.
        n = len(d)
        signs = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        null = np.mean(signs * d[None, :], axis=1)
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice((-1.0, 1.0), size=(int(n_perm), len(d)))
        null = np.mean(signs * d[None, :], axis=1)
    if alternative == "greater":
        return float((np.sum(null >= observed) + 1) / (len(null) + 1))
    if alternative == "less":
        return float((np.sum(null <= observed) + 1) / (len(null) + 1))
    return float((np.sum(np.abs(null) >= abs(observed)) + 1) / (len(null) + 1))


def holm_adjust(pvalues: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    finite = np.where(np.isfinite(p))[0]
    if not len(finite):
        return out
    order_local = np.argsort(p[finite])
    ordered_idx = finite[order_local]
    m = len(ordered_idx)
    running = 0.0
    for rank, idx in enumerate(ordered_idx):
        adjusted = min(1.0, (m - rank) * p[idx])
        running = max(running, adjusted)
        out[idx] = running
    return out


def safe_kendall(x: Sequence[float], y: Sequence[float]) -> float:
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    return float(kendalltau(a[ok], b[ok]).statistic)


def condition_similarity_matrix(ranks: np.ndarray, units: np.ndarray) -> np.ndarray:
    ranks = np.asarray(ranks, dtype=float)
    units = np.asarray(units, dtype=int)
    c = ranks.shape[0]
    out = np.full((c, c), np.nan, dtype=np.float32)
    for i in range(c):
        for j in range(i, c):
            tau = safe_kendall(ranks[i, units], ranks[j, units])
            out[i, j] = out[j, i] = tau
    return out


def cross_validated_epoch_transfer(
    ranks_a: np.ndarray,
    peak_a: np.ndarray,
    fixed_units_a: np.ndarray,
    ranks_b: np.ndarray,
    peak_b: np.ndarray,
    fixed_units_b: np.ndarray,
    *,
    n_splits: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Estimate same- and cross-epoch order fit on held-out replay/trajectory conditions.

    Unit sets are fixed to the full-data-selected units, following the fixed-unit split-half analysis. Order itself is re-estimated only from the
    training half on every split. The held-out half is never used to order units.
    """
    if ranks_a.shape[0] != ranks_b.shape[0]:
        raise ValueError("Epoch arrays must contain the same conditions")
    c = ranks_a.shape[0]
    rng = np.random.default_rng(seed)
    rows: List[Dict] = []
    specs = [
        ("a", ranks_a, peak_a, np.asarray(fixed_units_a, dtype=int), peak_b),
        ("b", ranks_b, peak_b, np.asarray(fixed_units_b, dtype=int), peak_a),
    ]
    for split in range(int(n_splits)):
        perm = rng.permutation(c)
        train = perm[: c // 2]
        test = perm[c // 2 :]
        for source, ranks_src, peak_same, units, peak_cross in specs:
            if len(units) < 3:
                same = cross = np.nan
            else:
                order = order_from_train_ranks(ranks_src[train], units)
                same = mean_condition_kendall_fast(peak_same[test], order)
                cross = mean_condition_kendall_fast(peak_cross[test], order)
            rows.append(
                {
                    "split": split,
                    "source_epoch": source,
                    "same_epoch_tau": same,
                    "cross_epoch_tau": cross,
                    "specificity": same - cross if np.isfinite(same) and np.isfinite(cross) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def aggregate_prefixes_at_seed_level(df: pd.DataFrame, value_columns: Sequence[str]) -> pd.DataFrame:
    required = {"training_seed", "condition"}
    if not required.issubset(df.columns):
        raise KeyError(f"Missing columns: {required - set(df.columns)}")
    cols = [c for c in value_columns if c in df.columns]
    return df.groupby(["training_seed", "condition"], as_index=False)[cols].mean(numeric_only=True)


def row_normalize(matrix: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    lo = np.nanpercentile(x, 2, axis=1, keepdims=True)
    hi = np.nanpercentile(x, 98, axis=1, keepdims=True)
    return np.clip((x - lo) / (hi - lo + eps), 0.0, 1.0).astype(np.float32)


def select_example_index(values: Sequence[float], mode: str = "median") -> int:
    x = np.asarray(values, dtype=float)
    good = np.where(np.isfinite(x))[0]
    if not len(good):
        return 0
    if mode == "strongest":
        return int(good[np.nanargmax(x[good])])
    target = np.nanmedian(x[good])
    return int(good[np.nanargmin(np.abs(x[good] - target))])


def finite_offdiag(matrix: np.ndarray) -> np.ndarray:
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        return np.array([], dtype=float)
    x = m[~np.eye(m.shape[0], dtype=bool)]
    return x[np.isfinite(x)]
