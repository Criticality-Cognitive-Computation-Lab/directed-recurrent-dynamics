#!/usr/bin/env python3
"""Reciprocal E->E weight interventions for NeuroFlow fp16 weight files."""
from __future__ import annotations

import shutil
import sys
import os
import tempfile
from pathlib import Path

import numpy as np

PACKAGE_PARENT = Path(__file__).resolve().parents[1]
SHUFFLE_DIR = PACKAGE_PARENT / "06_weight_shuffle"
if not SHUFFLE_DIR.exists():  # staging package lives under paper/
    SHUFFLE_DIR = PACKAGE_PARENT.parent / "codes" / "06_weight_shuffle"
if not SHUFFLE_DIR.exists():
    raise FileNotFoundError("cannot locate sibling 06_weight_shuffle package")
sys.path.insert(0, str(SHUFFLE_DIR))
# The shared helper uses numba(cache=True). Put its cache in a writable location
# even when the source tree is mounted read-only.
os.environ.setdefault(
    "NUMBA_CACHE_DIR",
    str(Path(tempfile.gettempdir()) / "neuroflow_numba_cache"),
)
from weight_topology import (  # noqa: E402
    Topology, build_offsets, ee_offset_mask_for_pre_parity, infer_weight_shape,
)

def _reverse_offset_index(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    lookup = {(int(y), int(x)): k for k, (y, x) in enumerate(zip(dy, dx))}
    return np.asarray([lookup[(-int(y), -int(x))] for y, x in zip(dy, dx)], dtype=np.int32)


def _transform_reciprocal_pairs(weights, dx, dy, reverse, grid, mode, block_size):
    """Transform reciprocal pairs with bounded-memory NumPy operations.

    Numba's CPU target cannot accept float16 arrays. Each block therefore uses
    NumPy advanced indexing, converts only selected values to float32 for the
    mean, and writes the results back to the fp16 memmap.
    """
    n_neurons, n_offsets = weights.shape
    offsets = np.arange(n_offsets, dtype=np.int32)
    changed = 0
    for start in range(0, n_neurons, block_size):
        pre = np.arange(start, min(start + block_size, n_neurons), dtype=np.int32)
        pr = pre // grid
        pc = pre % grid
        pre_e = ~(((pr & 1) == 1) & ((pc & 1) == 1))
        post_r = (pr[:, None] + dy[None, :]) % grid
        post_c = (pc[:, None] + dx[None, :]) % grid
        post = post_r * grid + post_c
        post_e = ~(((post_r & 1) == 1) & ((post_c & 1) == 1))
        mask = pre_e[:, None] & post_e & (pre[:, None] < post)
        local_i, k = np.nonzero(mask)
        if k.size == 0:
            continue
        pre_idx = pre[local_i]
        post_idx = post[local_i, k].astype(np.int32, copy=False)
        reverse_k = reverse[k]
        # Copies are essential because the two advanced assignments target the
        # same memmap and must both use the original pair values.
        a = np.asarray(weights[pre_idx, k], dtype=np.float32)
        b = np.asarray(weights[post_idx, reverse_k], dtype=np.float32)
        if mode == "symmetrized":
            value = ((a + b) * np.float32(0.5)).astype(np.float16)
            weights[pre_idx, k] = value
            weights[post_idx, reverse_k] = value
        else:
            weights[pre_idx, k] = b.astype(np.float16)
            weights[post_idx, reverse_k] = a.astype(np.float16)
        changed += int(k.size)
    return changed


def transform_weights(
    source: Path,
    destination: Path,
    mode: str,
    overwrite: bool = False,
    block_size: int = 64,
):
    """Create W_sym=(W+W.T)/2 or W_reversed=W.T on reciprocal E->E edges."""
    if mode not in {"symmetrized", "reversed"}:
        raise ValueError(f"unknown mode: {mode}")
    if block_size < 1:
        raise ValueError("block_size must be positive")
    topology = Topology()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        return {"status": "exists", "path": str(destination)}
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    tmp.unlink(missing_ok=True)
    shutil.copyfile(source, tmp)
    shape = infer_weight_shape(tmp, topology)
    dx, dy, _ = build_offsets(topology.radius_e)
    if len(dx) != shape[1]:
        raise ValueError(f"offset mismatch: topology={len(dx)}, file={shape[1]}")
    reverse = _reverse_offset_index(dx, dy)
    weights = np.memmap(tmp, dtype=np.float16, mode="r+", shape=shape)
    changed = int(_transform_reciprocal_pairs(
        weights, dx, dy, reverse, topology.grid_size, mode, block_size,
    ))
    weights.flush()
    del weights
    tmp.replace(destination)
    return {"status": "created", "path": str(destination), "mode": mode,
            "reciprocal_pairs_changed": changed}


def transform_weight_variants(source, sym_destination, reversed_destination, *,
                              overwrite=False, block_size=64):
    """Create symmetric and transposed variants in one source traversal."""
    topology = Topology()
    outputs = {"symmetrized": Path(sym_destination), "reversed": Path(reversed_destination)}
    pending = {m: d for m, d in outputs.items() if overwrite or not d.exists()}
    if not pending:
        return {m: {"status": "exists", "path": str(d), "mode": m}
                for m, d in outputs.items()}
    tmp_paths = {}
    for mode, dst in pending.items():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        tmp.unlink(missing_ok=True)
        shutil.copyfile(source, tmp)
        tmp_paths[mode] = tmp
    shape = infer_weight_shape(source, topology)
    dx, dy, _ = build_offsets(topology.radius_e)
    reverse = _reverse_offset_index(dx, dy)
    src = np.memmap(source, dtype=np.float16, mode="r", shape=shape)
    dsts = {m: np.memmap(p, dtype=np.float16, mode="r+", shape=shape)
            for m, p in tmp_paths.items()}
    changed = 0
    grid = topology.grid_size
    for start in range(0, shape[0], block_size):
        pre = np.arange(start, min(start + block_size, shape[0]), dtype=np.int32)
        pr, pc = pre // grid, pre % grid
        pre_e = ~(((pr & 1) == 1) & ((pc & 1) == 1))
        post_r = (pr[:, None] + dy[None, :]) % grid
        post_c = (pc[:, None] + dx[None, :]) % grid
        post = post_r * grid + post_c
        post_e = ~(((post_r & 1) == 1) & ((post_c & 1) == 1))
        ii, k = np.nonzero(pre_e[:, None] & post_e & (pre[:, None] < post))
        if not k.size:
            continue
        pi = pre[ii]
        qi = post[ii, k].astype(np.int32, copy=False)
        rk = reverse[k]
        a = np.asarray(src[pi, k], dtype=np.float32)
        b = np.asarray(src[qi, rk], dtype=np.float32)
        if "symmetrized" in dsts:
            mean = ((a + b) * np.float32(0.5)).astype(np.float16)
            dsts["symmetrized"][pi, k] = mean
            dsts["symmetrized"][qi, rk] = mean
        if "reversed" in dsts:
            dsts["reversed"][pi, k] = b.astype(np.float16)
            dsts["reversed"][qi, rk] = a.astype(np.float16)
        changed += int(k.size)
    del src
    results = {}
    for mapped in dsts.values():
        mapped.flush()
    del mapped
    dsts.clear()
    for mode in tmp_paths:
        tmp_paths[mode].replace(outputs[mode])
        results[mode] = {"status": "created", "path": str(outputs[mode]),
                         "mode": mode, "reciprocal_pairs_changed": changed}
    for mode, dst in outputs.items():
        results.setdefault(mode, {"status": "exists", "path": str(dst), "mode": mode})
    return results


def reciprocal_error(path: Path, sample_pairs: int = 100_000, seed: int = 0) -> float:
    """Sample mean absolute |W_ij-W_ji| over E->E reciprocal pairs."""
    topology = Topology()
    shape = infer_weight_shape(path, topology)
    dx, dy, _ = build_offsets(topology.radius_e)
    reverse = _reverse_offset_index(dx, dy)
    weights = np.memmap(path, dtype=np.float16, mode="r", shape=shape)
    rng = np.random.default_rng(seed)
    errors = []
    while len(errors) < sample_pairs:
        pre = int(rng.integers(shape[0]))
        pr, pc = divmod(pre, topology.grid_size)
        if (pr & 1) and (pc & 1):
            continue
        k = int(rng.integers(shape[1]))
        qr = (pr + int(dy[k])) % topology.grid_size
        qc = (pc + int(dx[k])) % topology.grid_size
        if (qr & 1) and (qc & 1):
            continue
        post = qr * topology.grid_size + qc
        errors.append(abs(float(weights[pre, k]) - float(weights[post, reverse[k]])))
    return float(np.mean(errors))
