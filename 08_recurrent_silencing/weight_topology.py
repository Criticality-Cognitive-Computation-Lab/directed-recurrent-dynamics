#!/usr/bin/env python3
"""Topology helpers for the 250x250 periodic NeuroFlow circuit.

The CUDA backend stores all outgoing edges of neuron 0, then neuron 1, etc.
Because DE == DI and periodic boundaries are enabled, every neuron has the same
ordered displacement list. Therefore a full fp16 weight file can be viewed as
[n_neurons, n_offsets] without materializing the edge list.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import math
import os
import shutil
import tempfile

import numpy as np

try:
    from numba import njit, prange
except Exception:  # pragma: no cover
    njit = None
    prange = range


@dataclass(frozen=True)
class Topology:
    grid_size: int = 250
    radius_e: int = 45
    radius_i: int = 45
    sigma_e: float = 18.0
    weight_e: float = 0.18
    weight_i: float = 0.0578

    @property
    def n_neurons(self) -> int:
        return self.grid_size * self.grid_size


def build_offsets(radius: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dx: List[int] = []
    dy: List[int] = []
    d2: List[int] = []
    r2 = radius * radius
    # Exact order in k_fill_edges: dy outer, dx inner.
    for ddy in range(-radius, radius + 1):
        for ddx in range(-radius, radius + 1):
            if ddx == 0 and ddy == 0:
                continue
            sq = ddx * ddx + ddy * ddy
            if sq <= r2:
                dx.append(ddx)
                dy.append(ddy)
                d2.append(sq)
    return (
        np.asarray(dx, dtype=np.int16),
        np.asarray(dy, dtype=np.int16),
        np.asarray(d2, dtype=np.int32),
    )


def is_inhibitory_rc(row: np.ndarray | int, col: np.ndarray | int) -> np.ndarray | bool:
    return ((np.asarray(row) & 1) == 1) & ((np.asarray(col) & 1) == 1)


def presynaptic_indices_by_e_parity(grid_size: int) -> Dict[int, np.ndarray]:
    """Return E presynaptic indices for parity classes 0=(0,0),1=(0,1),2=(1,0)."""
    idx = np.arange(grid_size * grid_size, dtype=np.int32)
    r = idx // grid_size
    c = idx % grid_size
    out: Dict[int, np.ndarray] = {}
    out[0] = idx[((r & 1) == 0) & ((c & 1) == 0)]
    out[1] = idx[((r & 1) == 0) & ((c & 1) == 1)]
    out[2] = idx[((r & 1) == 1) & ((c & 1) == 0)]
    return out


def ee_offset_mask_for_pre_parity(
    dx: np.ndarray,
    dy: np.ndarray,
    pre_class: int,
) -> np.ndarray:
    if pre_class == 0:
        pr, pc = 0, 0
    elif pre_class == 1:
        pr, pc = 0, 1
    elif pre_class == 2:
        pr, pc = 1, 0
    else:
        raise ValueError(pre_class)
    post_r = (pr + dy.astype(np.int32)) & 1
    post_c = (pc + dx.astype(np.int32)) & 1
    return ~((post_r == 1) & (post_c == 1))


def grouped_ee_offsets(
    dx: np.ndarray,
    dy: np.ndarray,
    d2: np.ndarray,
    pre_class: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Concatenated exact-distance groups of E->E offset positions.

    Groups of size one are omitted because shuffling them has no effect.
    """
    ee = ee_offset_mask_for_pre_parity(dx, dy, pre_class)
    indices: List[int] = []
    ptr = [0]
    for dist in np.unique(d2[ee]):
        group = np.flatnonzero(ee & (d2 == dist)).astype(np.int32)
        if len(group) <= 1:
            continue
        indices.extend(group.tolist())
        ptr.append(len(indices))
    return np.asarray(ptr, dtype=np.int64), np.asarray(indices, dtype=np.int32)


def infer_weight_shape(path: Path, topology: Topology) -> Tuple[int, int]:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.stat().st_size % 2 != 0:
        raise ValueError(f"fp16 weight file has odd byte size: {path}")
    numel = path.stat().st_size // 2
    if numel % topology.n_neurons != 0:
        raise ValueError(
            f"weight count {numel} is not divisible by n_neurons={topology.n_neurons}"
        )
    return topology.n_neurons, numel // topology.n_neurons


if njit is not None:
    @njit(cache=True)
    def _xorshift64star(x: np.uint64) -> np.uint64:
        x ^= x >> np.uint64(12)
        x ^= x << np.uint64(25)
        x ^= x >> np.uint64(27)
        return x * np.uint64(2685821657736338717)


    @njit(parallel=True, cache=True)
    def _shuffle_rows_uint16(
        bits: np.ndarray,
        pre_indices: np.ndarray,
        group_ptr: np.ndarray,
        group_indices: np.ndarray,
        seed: int,
    ) -> None:
        for ii in prange(pre_indices.size):
            pre = int(pre_indices[ii])
            state = np.uint64(seed) ^ (np.uint64(pre + 1) * np.uint64(0x9E3779B97F4A7C15))
            for g in range(group_ptr.size - 1):
                start = int(group_ptr[g])
                stop = int(group_ptr[g + 1])
                # Fisher-Yates shuffle of encoded fp16 values. Exact-distance
                # groups have identical baseline weights, so this is also an
                # exact permutation of learned delta weights.
                for k in range(stop - 1, start, -1):
                    state = _xorshift64star(state)
                    span = k - start + 1
                    j = start + int(state % np.uint64(span))
                    a = int(group_indices[k])
                    b = int(group_indices[j])
                    tmp = bits[pre, a]
                    bits[pre, a] = bits[pre, b]
                    bits[pre, b] = tmp


    @njit(parallel=True, cache=True)
    def _zero_rows_uint16(
        bits: np.ndarray,
        pre_indices: np.ndarray,
        ee_indices: np.ndarray,
    ) -> None:
        for ii in prange(pre_indices.size):
            pre = int(pre_indices[ii])
            for jj in range(ee_indices.size):
                bits[pre, int(ee_indices[jj])] = np.uint16(0)
else:  # pragma: no cover
    _shuffle_rows_uint16 = None
    _zero_rows_uint16 = None


def make_distance_matched_shuffle(
    source: Path,
    destination: Path,
    *,
    topology: Topology,
    seed: int,
    overwrite: bool = False,
) -> Dict[str, int | str]:
    """Shuffle E->E weights within presynaptic neuron and exact distance.

    This preserves exactly, for each excitatory presynaptic neuron:
      * the multiset and sum of outgoing E->E weights,
      * the number of E->E edges at every exact distance,
      * all E->I and all inhibitory-presynaptic weights.
    It destroys the consistent angular arrangement of learned changes.
    """
    if njit is None:
        raise RuntimeError("numba is required for the large weight-file shuffle")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        return {"status": "exists", "path": str(destination)}
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    shutil.copyfile(source, tmp)

    n_neurons, n_offsets_file = infer_weight_shape(tmp, topology)
    dx, dy, d2 = build_offsets(topology.radius_e)
    if len(dx) != n_offsets_file:
        raise ValueError(
            f"topology has {len(dx)} offsets but file implies {n_offsets_file}. "
            "Check grid/radius/PBC and ensure DE==DI."
        )
    bits = np.memmap(tmp, dtype=np.uint16, mode="r+", shape=(n_neurons, n_offsets_file))
    pre_classes = presynaptic_indices_by_e_parity(topology.grid_size)
    for cls in (0, 1, 2):
        ptr, indices = grouped_ee_offsets(dx, dy, d2, cls)
        _shuffle_rows_uint16(bits, pre_classes[cls], ptr, indices, int(seed + cls * 1_000_003))
        bits.flush()
    del bits
    tmp.replace(destination)
    return {
        "status": "created",
        "path": str(destination),
        "n_neurons": n_neurons,
        "n_offsets": n_offsets_file,
        "seed": int(seed),
    }


def make_ee_silenced_weights(
    source: Path,
    destination: Path,
    *,
    topology: Topology,
    overwrite: bool = False,
) -> Dict[str, int | str]:
    """Create E->E-silenced weights with a race-safe atomic replacement.

    A unique temporary file is used in the destination directory. This prevents
    concurrent verification scripts from deleting or replacing one another's
    fixed ``Weights_final.bin.tmp`` file.
    """
    if njit is None:
        raise RuntimeError("numba is required for the large weight-file transformation")
    source = Path(source)
    destination = Path(destination)
    if not source.exists() or source.stat().st_size <= 0:
        raise FileNotFoundError(source)

    destination.parent.mkdir(parents=True, exist_ok=True)
    expected_bytes = source.stat().st_size
    if destination.exists() and not overwrite:
        if destination.stat().st_size == expected_bytes and expected_bytes > 0:
            return {"status": "exists", "path": str(destination)}
        # A truncated destination is never accepted as a completed weight file.
        destination.unlink()

    fd, tmp_name = tempfile.mkstemp(
        prefix=destination.name + ".tmp.",
        suffix=".part",
        dir=str(destination.parent),
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        shutil.copyfile(source, tmp)
        n_neurons, n_offsets_file = infer_weight_shape(tmp, topology)
        dx, dy, _ = build_offsets(topology.radius_e)
        if len(dx) != n_offsets_file:
            raise ValueError(f"offset mismatch: topology={len(dx)} file={n_offsets_file}")
        bits = np.memmap(tmp, dtype=np.uint16, mode="r+", shape=(n_neurons, n_offsets_file))
        pre_classes = presynaptic_indices_by_e_parity(topology.grid_size)
        for cls in (0, 1, 2):
            ee_indices = np.flatnonzero(ee_offset_mask_for_pre_parity(dx, dy, cls)).astype(np.int32)
            _zero_rows_uint16(bits, pre_classes[cls], ee_indices)
            bits.flush()
        del bits

        if tmp.stat().st_size != expected_bytes:
            raise RuntimeError(
                f"temporary weight size {tmp.stat().st_size} != source size {expected_bytes}"
            )
        os.replace(tmp, destination)
        if destination.stat().st_size != expected_bytes:
            raise RuntimeError(
                f"destination weight size {destination.stat().st_size} != source size {expected_bytes}"
            )
    finally:
        tmp.unlink(missing_ok=True)

    return {
        "status": "created",
        "path": str(destination),
        "n_neurons": n_neurons,
        "n_offsets": n_offsets_file,
        "bytes": expected_bytes,
    }


def initial_e_weight(d2: np.ndarray, topology: Topology) -> np.ndarray:
    return topology.weight_e * np.exp(-np.asarray(d2, dtype=np.float64) / topology.sigma_e)


def sampled_direction_metrics(
    weight_path: Path,
    *,
    topology: Topology,
    sample_presynaptic: int = 3000,
    seed: int = 0,
) -> Dict[str, float | int]:
    """Estimate directionality of positive learned E->E changes from sampled rows."""
    n_neurons, n_offsets_file = infer_weight_shape(weight_path, topology)
    dx, dy, d2 = build_offsets(topology.radius_e)
    if len(dx) != n_offsets_file:
        raise ValueError("offset mismatch")
    weights = np.memmap(weight_path, dtype=np.float16, mode="r", shape=(n_neurons, n_offsets_file))
    classes = presynaptic_indices_by_e_parity(topology.grid_size)
    all_e = np.concatenate([classes[0], classes[1], classes[2]])
    rng = np.random.default_rng(seed)
    chosen = rng.choice(all_e, size=min(sample_presynaptic, len(all_e)), replace=False)
    train = np.asarray([1.0, 1.0], dtype=np.float64)
    train /= np.linalg.norm(train)
    vec = np.zeros(2, dtype=np.float64)
    positive_mass = 0.0
    forward_mass = 0.0
    reverse_mass = 0.0
    n_edges = 0
    base = initial_e_weight(d2, topology)
    for pre in chosen:
        r, c = divmod(int(pre), topology.grid_size)
        if (r & 1) == 0 and (c & 1) == 0:
            cls = 0
        elif (r & 1) == 0:
            cls = 1
        else:
            cls = 2
        ee = ee_offset_mask_for_pre_parity(dx, dy, cls)
        delta = weights[int(pre)].astype(np.float32) - base.astype(np.float32)
        pos = np.maximum(delta[ee], 0.0).astype(np.float64)
        disp = np.column_stack([dy[ee], dx[ee]]).astype(np.float64)
        vec += np.sum(disp * pos[:, None], axis=0)
        projection = disp @ train
        forward_mass += float(np.sum(pos[projection > 0]))
        reverse_mass += float(np.sum(pos[projection < 0]))
        positive_mass += float(np.sum(pos))
        n_edges += int(np.sum(ee))
    norm = float(np.linalg.norm(vec))
    alignment = float(vec @ train / norm) if norm > 0 else float("nan")
    return {
        "sample_presynaptic": int(len(chosen)),
        "sample_edges": int(n_edges),
        "positive_delta_mass": positive_mass,
        "direction_alignment": alignment,
        "forward_positive_mass": forward_mass,
        "reverse_positive_mass": reverse_mass,
        "forward_reverse_ratio": forward_mass / max(reverse_mass, 1e-12),
    }
