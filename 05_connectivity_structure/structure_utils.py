from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


WEIGHT_DTYPE = np.dtype("<f2")


def load_summary(path: str | os.PathLike) -> Dict:
    import torch

    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict):
        raise TypeError(f"Expected a dictionary in {path}, found {type(obj)!r}")
    return obj


def parse_seed_spec(raw: str | None) -> List[int]:
    if raw is None:
        return []
    raw = raw.strip()
    if not raw or raw.lower() == "auto":
        return []
    out: List[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start, end = [int(x.strip()) for x in item.split("-", 1)]
            step = 1 if end >= start else -1
            out.extend(range(start, end + step, step))
        else:
            out.append(int(item))
    return list(dict.fromkeys(out))


def condition_paths(results_root: str, seed: int, condition: str) -> Dict[str, str]:
    exp_dir = os.path.join(results_root, f"Seed{seed}", condition)
    return {
        "exp_dir": exp_dir,
        "summary": os.path.join(exp_dir, "summary.pt"),
        "weights": os.path.join(exp_dir, "Weights_final.bin"),
    }


def discover_complete_seeds(results_root: str, conditions: Sequence[str]) -> List[int]:
    root = Path(results_root)
    if not root.is_dir():
        return []
    seeds: List[int] = []
    for child in root.iterdir():
        if not child.is_dir() or not child.name.startswith("Seed"):
            continue
        try:
            seed = int(child.name[4:])
        except ValueError:
            continue
        complete = True
        for condition in conditions:
            paths = condition_paths(results_root, seed, condition)
            if not (os.path.isfile(paths["summary"]) and os.path.isfile(paths["weights"])):
                complete = False
                break
        if complete:
            seeds.append(seed)
    return sorted(seeds)


def is_inhibitory(indices: np.ndarray, grid_size: int) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    rows = indices // grid_size
    cols = indices % grid_size
    return (rows % 2 == 1) & (cols % 2 == 1)


def toroidal_signed_delta(target: np.ndarray, source: np.ndarray, grid_size: int) -> np.ndarray:
    """Shortest signed displacement target-source on a periodic one-dimensional axis."""
    delta = (np.asarray(target, dtype=np.int64) - np.asarray(source, dtype=np.int64)) % grid_size
    half = grid_size // 2
    delta = np.where(delta > half, delta - grid_size, delta)
    # CUDA excludes the -half duplicate for even grids. Distances used here are much smaller
    # than half the grid in the supplied model, so the ambiguous case should not occur.
    return delta.astype(np.int32, copy=False)


def translate_indices(indices: np.ndarray, shift_row: int, shift_col: int, grid_size: int) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    rows = (indices // grid_size + shift_row) % grid_size
    cols = (indices % grid_size + shift_col) % grid_size
    return (rows * grid_size + cols).astype(np.int32)


@dataclass(frozen=True)
class NetworkLayout:
    grid_size: int
    n_neurons: int
    de: float
    di: float
    sigma_e: float
    sigma_i: float
    we: float
    wi: float
    is_pbc: bool
    row_ptr: np.ndarray
    e_drow: np.ndarray
    e_dcol: np.ndarray
    e_d2: np.ndarray
    i_drow: np.ndarray
    i_dcol: np.ndarray
    i_d2: np.ndarray
    e_lookup: np.ndarray
    e_initial_saved: np.ndarray
    n_edges: int

    @property
    def e_radius_box(self) -> int:
        return int(math.ceil(self.de))


def _cuda_ordered_offsets(radius: float, grid_size: int, is_pbc: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r_box = int(math.ceil(radius))
    if is_pbc:
        r_box = min(r_box, grid_size // 2)
    drow: List[int] = []
    dcol: List[int] = []
    d2s: List[int] = []
    r2_limit = radius * radius
    for dy in range(-r_box, r_box + 1):
        for dx in range(-r_box, r_box + 1):
            if is_pbc and grid_size % 2 == 0:
                half = grid_size // 2
                if dx == -half or dy == -half:
                    continue
            if dy == 0 and dx == 0:
                continue
            d2 = dy * dy + dx * dx
            if d2 <= r2_limit:
                drow.append(dy)
                dcol.append(dx)
                d2s.append(d2)
    return (
        np.asarray(drow, dtype=np.int16),
        np.asarray(dcol, dtype=np.int16),
        np.asarray(d2s, dtype=np.int32),
    )


def build_network_layout(config: Dict, match_saved_precision: bool = True) -> NetworkLayout:
    grid_size = int(config.get("grid_size", 250))
    n_neurons = int(config.get("n_neurons", grid_size * grid_size))
    if n_neurons != grid_size * grid_size:
        raise ValueError(f"n_neurons={n_neurons} does not match grid_size^2={grid_size * grid_size}")

    de = float(config["DE"])
    di = float(config["DI"])
    sigma_e = float(config["SigmaE"])
    sigma_i = float(config["SigmaI"])
    we = float(config["WE"])
    wi = float(config["WI"])
    is_pbc = bool(config.get("is_pbc", True))
    if not is_pbc:
        raise NotImplementedError(
            "This analysis currently expects the periodic lattice used in the supplied simulations."
        )

    e_drow, e_dcol, e_d2 = _cuda_ordered_offsets(de, grid_size, is_pbc)
    i_drow, i_dcol, i_d2 = _cuda_ordered_offsets(di, grid_size, is_pbc)

    all_indices = np.arange(n_neurons, dtype=np.int64)
    inh = is_inhibitory(all_indices, grid_size)
    degrees = np.where(inh, len(i_drow), len(e_drow)).astype(np.int64)
    row_ptr = np.empty(n_neurons + 1, dtype=np.int64)
    row_ptr[0] = 0
    np.cumsum(degrees, out=row_ptr[1:])
    n_edges = int(row_ptr[-1])

    radius_box = int(math.ceil(de))
    lookup = np.full((2 * radius_box + 1, 2 * radius_box + 1), -1, dtype=np.int32)
    lookup[e_drow.astype(np.int32) + radius_box, e_dcol.astype(np.int32) + radius_box] = np.arange(
        len(e_drow), dtype=np.int32
    )

    if sigma_e > 1e6:
        initial = np.full(len(e_d2), we, dtype=np.float32)
    else:
        initial = (we * np.exp(-e_d2.astype(np.float64) / sigma_e)).astype(np.float32)
    if match_saved_precision:
        initial = initial.astype(WEIGHT_DTYPE).astype(np.float32)

    return NetworkLayout(
        grid_size=grid_size,
        n_neurons=n_neurons,
        de=de,
        di=di,
        sigma_e=sigma_e,
        sigma_i=sigma_i,
        we=we,
        wi=wi,
        is_pbc=is_pbc,
        row_ptr=row_ptr,
        e_drow=e_drow,
        e_dcol=e_dcol,
        e_d2=e_d2,
        i_drow=i_drow,
        i_dcol=i_dcol,
        i_d2=i_d2,
        e_lookup=lookup,
        e_initial_saved=initial,
        n_edges=n_edges,
    )


def validate_weight_file(path: str, layout: NetworkLayout) -> None:
    expected_bytes = layout.n_edges * WEIGHT_DTYPE.itemsize
    actual_bytes = os.path.getsize(path)
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"Unexpected weight-file size for {path}: got {actual_bytes:,} bytes, "
            f"expected {expected_bytes:,} ({layout.n_edges:,} fp16 weights). "
            "Use Weights_final.bin, which contains one final snapshot."
        )


def open_weight_memmap(path: str, layout: NetworkLayout) -> np.memmap:
    validate_weight_file(path, layout)
    return np.memmap(path, dtype=WEIGHT_DTYPE, mode="r", shape=(layout.n_edges,))


def generate_trajectory_populations(
    grid_size: int,
    phase_duration: int,
    radius: float,
    amplitude: float,
    bounds: Tuple[float, float],
    speed: float,
) -> Dict[str, object]:
    """Recover excitatory P_m sets using the bundled input_gen implementation.

    The bundled helper follows make_moving_tracks exactly and validates representative
    positions against input_gen.make_patch, while avoiding the dense 330-MB input tensor.
    """
    from input_gen import make_moving_track_population_indices

    groups, centers, phase_ends = make_moving_track_population_indices(
        grid_size=grid_size,
        phase_duration=phase_duration,
        radius=radius,
        bounds=bounds,
        speed=speed,
        excitatory_only=True,
        validate_against_make_patch=True,
    )
    return {
        "groups": groups,
        "centers": centers,
        "phase_ends": phase_ends,
        "input_cycle": int(phase_ends[-1]),
    }


def population_indices_at_center(
    grid_size: int,
    center: Tuple[int, int],
    radius: float,
    excitatory_only: bool = True,
) -> np.ndarray:
    """Return the circular patch population at an arbitrary lattice center.

    This reproduces ``input_gen.make_patch`` on the periodic lattice without allocating
    a dense grid. The returned indices are sorted and unique.
    """
    row0, col0 = int(center[0]) % grid_size, int(center[1]) % grid_size
    r_box = int(math.ceil(radius))
    indices: List[int] = []
    r2 = float(radius) ** 2
    for drow in range(-r_box, r_box + 1):
        for dcol in range(-r_box, r_box + 1):
            if drow * drow + dcol * dcol > r2:
                continue
            row = (row0 + drow) % grid_size
            col = (col0 + dcol) % grid_size
            if excitatory_only and (row % 2 == 1) and (col % 2 == 1):
                continue
            indices.append(row * grid_size + col)
    return np.asarray(sorted(set(indices)), dtype=np.int32)


def _symmetric_displacements(drow: int, dcol: int) -> List[Tuple[int, int]]:
    """Return the exact distance-matched orientation orbit of a lattice step.

    For the trained step (3, 3), this yields the four diagonal directions
    (3, 3), (3, -3), (-3, 3), and (-3, -3).  Signed permutations are used
    when the two absolute components differ.  The returned set is symmetric,
    so its vector sum is exactly zero.
    """
    a, b = abs(int(drow)), abs(int(dcol))
    candidates = set()
    component_orders = {(a, b), (b, a)}
    for x, y in component_orders:
        sx_values = (1, -1) if x != 0 else (1,)
        sy_values = (1, -1) if y != 0 else (1,)
        for sx in sx_values:
            for sy in sy_values:
                candidates.add((sx * x, sy * y))
    candidates.discard((0, 0))
    return sorted(candidates)


def sample_random_off_trajectory_pairs(
    groups: Sequence[np.ndarray],
    centers: np.ndarray,
    grid_size: int,
    radius: float,
    controls_per_transition: int,
    selection_seed: int = 20260715,
) -> Dict[str, object]:
    """Sample direction-balanced, distance-matched controls outside the trajectory.

    Each trained transition is matched by local control pairs with the same
    center-to-center distance and patch geometry, but with orientations sampled
    from the complete symmetric orientation set of that displacement.  For the
    current (3, 3) trajectory step, every transition receives equal numbers of
    (3, 3), (3, -3), (-3, 3), and (-3, -3) controls.  Control locations are
    sampled independently from unstimulated regions.

    Exact directional balance removes any preferred control direction while
    preserving population size, connection-distance distribution, E/I parity,
    and the initial-weight distribution.  ``controls_per_transition`` must be a
    multiple of the number of available orientations (four for the current
    trajectory).
    """
    if controls_per_transition < 1:
        raise ValueError("controls_per_transition must be at least one")
    centers = np.asarray(centers, dtype=np.int32)
    if len(groups) != len(centers):
        raise ValueError("groups and centers must have the same length")

    trained_union = np.unique(np.concatenate([np.asarray(g, dtype=np.int32) for g in groups]))
    trained_mask = np.zeros(grid_size * grid_size, dtype=bool)
    trained_mask[trained_union] = True
    rng = np.random.default_rng(selection_seed)

    candidate_cache: Dict[Tuple[int, int, int, int, int, int], np.ndarray] = {}
    used_centers: set[Tuple[int, int]] = set()

    pre_groups: List[np.ndarray] = []
    post_groups: List[np.ndarray] = []
    transition_ids: List[int] = []
    replicate_ids: List[int] = []
    direction_ids: List[int] = []
    pre_centers: List[Tuple[int, int]] = []
    post_centers: List[Tuple[int, int]] = []
    displacements: List[Tuple[int, int]] = []

    reference_orientations: List[Tuple[int, int]] | None = None

    for m in range(len(groups) - 1):
        trained_drow = int(toroidal_signed_delta(
            np.asarray([centers[m + 1, 0]]), np.asarray([centers[m, 0]]), grid_size
        )[0])
        trained_dcol = int(toroidal_signed_delta(
            np.asarray([centers[m + 1, 1]]), np.asarray([centers[m, 1]]), grid_size
        )[0])
        orientations = _symmetric_displacements(trained_drow, trained_dcol)
        if not orientations:
            raise RuntimeError(f"Transition {m} has no nonzero displacement")
        if controls_per_transition % len(orientations) != 0:
            raise ValueError(
                f"controls_per_transition={controls_per_transition} must be a multiple of "
                f"{len(orientations)} for exact direction balance; current orientations={orientations}"
            )
        if reference_orientations is None:
            reference_orientations = orientations

        parity_row = int(centers[m, 0] % 2)
        parity_col = int(centers[m, 1] % 2)
        expected_pre_size = int(len(groups[m]))
        expected_post_size = int(len(groups[m + 1]))

        # Repeat every orientation equally often, then shuffle assignment order.
        repeats = controls_per_transition // len(orientations)
        orientation_schedule = np.tile(np.arange(len(orientations), dtype=np.int16), repeats)
        rng.shuffle(orientation_schedule)

        for replicate, direction_id_raw in enumerate(orientation_schedule):
            direction_id = int(direction_id_raw)
            drow, dcol = orientations[direction_id]
            key = (parity_row, parity_col, drow, dcol, expected_pre_size, expected_post_size)

            if key not in candidate_cache:
                valid: List[Tuple[int, int]] = []
                for row in range(parity_row, grid_size, 2):
                    for col in range(parity_col, grid_size, 2):
                        post_center = ((row + drow) % grid_size, (col + dcol) % grid_size)
                        pre = population_indices_at_center(
                            grid_size, (row, col), radius, excitatory_only=True
                        )
                        post = population_indices_at_center(
                            grid_size, post_center, radius, excitatory_only=True
                        )
                        if len(pre) != expected_pre_size or len(post) != expected_post_size:
                            continue
                        if np.any(trained_mask[pre]) or np.any(trained_mask[post]):
                            continue
                        valid.append((row, col))
                if not valid:
                    raise RuntimeError(
                        f"No valid off-trajectory controls for orientation {(drow, dcol)} "
                        f"and transition type {key}"
                    )
                valid_array = np.asarray(valid, dtype=np.int16)
                candidate_cache[key] = valid_array[rng.permutation(len(valid_array))]

            candidates = candidate_cache[key]
            selected_anchor: Tuple[int, int] | None = None
            # Prefer globally unused anchors; allow reuse only if the pool is exhausted.
            for allow_reuse in (False, True):
                for row, col in candidates:
                    anchor = (int(row), int(col))
                    if not allow_reuse and anchor in used_centers:
                        continue
                    selected_anchor = anchor
                    break
                if selected_anchor is not None:
                    break
            if selected_anchor is None:
                raise RuntimeError(
                    f"Could not sample an off-trajectory control for transition {m}, "
                    f"orientation {(drow, dcol)}"
                )

            used_centers.add(selected_anchor)
            post_center = (
                (selected_anchor[0] + drow) % grid_size,
                (selected_anchor[1] + dcol) % grid_size,
            )
            pre = population_indices_at_center(
                grid_size, selected_anchor, radius, excitatory_only=True
            )
            post = population_indices_at_center(
                grid_size, post_center, radius, excitatory_only=True
            )
            if len(pre) != expected_pre_size or len(post) != expected_post_size:
                raise RuntimeError("Direction-balanced control failed population-size validation")
            if np.any(trained_mask[pre]) or np.any(trained_mask[post]):
                raise RuntimeError("Direction-balanced control overlaps the stimulated trajectory")

            pre_groups.append(pre)
            post_groups.append(post)
            transition_ids.append(m)
            replicate_ids.append(replicate)
            direction_ids.append(direction_id)
            pre_centers.append(selected_anchor)
            post_centers.append(post_center)
            displacements.append((drow, dcol))

    displacement_array = np.asarray(displacements, dtype=np.int16)
    if displacement_array.size and not np.all(displacement_array.sum(axis=0) == 0):
        raise RuntimeError(
            "Direction-balanced control construction failed: sampled displacement vectors do not sum to zero"
        )

    return {
        "pre_groups": pre_groups,
        "post_groups": post_groups,
        "transition_ids": np.asarray(transition_ids, dtype=np.int16),
        "replicate_ids": np.asarray(replicate_ids, dtype=np.int16),
        "direction_ids": np.asarray(direction_ids, dtype=np.int16),
        "pre_centers": np.asarray(pre_centers, dtype=np.int16),
        "post_centers": np.asarray(post_centers, dtype=np.int16),
        "displacements": displacement_array,
        "orientations": np.asarray(reference_orientations or [], dtype=np.int16),
        "controls_per_transition": int(controls_per_transition),
        "selection_seed": int(selection_seed),
    }


def _pair_edges(
    pre: np.ndarray,
    post: np.ndarray,
    layout: NetworkLayout,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return file indices and E-offset indices for existing pre->post edges."""
    pre = np.asarray(pre, dtype=np.int64)
    post = np.asarray(post, dtype=np.int64)
    if pre.size == 0 or post.size == 0:
        return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint16)
    if np.any(is_inhibitory(pre, layout.grid_size)) or np.any(is_inhibitory(post, layout.grid_size)):
        raise ValueError("Trajectory populations must contain excitatory neurons only")

    pre_rep = np.repeat(pre, post.size)
    post_tile = np.tile(post, pre.size)
    pre_row = pre_rep // layout.grid_size
    pre_col = pre_rep % layout.grid_size
    post_row = post_tile // layout.grid_size
    post_col = post_tile % layout.grid_size
    drow = toroidal_signed_delta(post_row, pre_row, layout.grid_size)
    dcol = toroidal_signed_delta(post_col, pre_col, layout.grid_size)

    rbox = layout.e_radius_box
    in_box = (np.abs(drow) <= rbox) & (np.abs(dcol) <= rbox)
    offsets = np.full(pre_rep.size, -1, dtype=np.int32)
    idx = np.flatnonzero(in_box)
    offsets[idx] = layout.e_lookup[drow[idx] + rbox, dcol[idx] + rbox]
    valid = offsets >= 0
    offset_idx = offsets[valid]
    edge_idx = layout.row_ptr[pre_rep[valid]] + offset_idx.astype(np.int64)
    if edge_idx.size and edge_idx.max() >= 2**32:
        raise OverflowError("Weight-file indices exceed uint32 capacity")
    return edge_idx.astype(np.uint32), offset_idx.astype(np.uint16)


def build_interaction_plan(groups: Sequence[np.ndarray], centers: np.ndarray, layout: NetworkLayout) -> Dict[str, np.ndarray]:
    m_count = len(groups)
    pair_ids: List[int] = []
    ptr = [0]
    edge_blocks: List[np.ndarray] = []
    initial_sums: List[float] = []
    denominators: List[float] = []

    group_radii: List[float] = []
    for m, group in enumerate(groups):
        rows = np.asarray(group, dtype=np.int64) // layout.grid_size
        cols = np.asarray(group, dtype=np.int64) % layout.grid_size
        drow = toroidal_signed_delta(rows, np.full(rows.size, centers[m, 0]), layout.grid_size)
        dcol = toroidal_signed_delta(cols, np.full(cols.size, centers[m, 1]), layout.grid_size)
        group_radii.append(float(np.sqrt(drow.astype(float) ** 2 + dcol.astype(float) ** 2).max()))
    max_group_radius = max(group_radii) if group_radii else 0.0
    max_pair_center_distance = layout.de + 2.0 * max_group_radius

    for a, post in enumerate(groups):
        for b, pre in enumerate(groups):
            cr_a, cc_a = centers[a]
            cr_b, cc_b = centers[b]
            dcr = int(toroidal_signed_delta(np.asarray([cr_a]), np.asarray([cr_b]), layout.grid_size)[0])
            dcc = int(toroidal_signed_delta(np.asarray([cc_a]), np.asarray([cc_b]), layout.grid_size)[0])
            if math.hypot(dcr, dcc) > max_pair_center_distance + 2.0:
                continue
            edges, offset_idx = _pair_edges(pre, post, layout)
            if edges.size == 0:
                continue
            pair_ids.append(a * m_count + b)
            edge_blocks.append(edges)
            ptr.append(ptr[-1] + edges.size)
            initial_sums.append(float(layout.e_initial_saved[offset_idx].sum(dtype=np.float64)))
            denominators.append(float(len(post) * len(pre)))

    return {
        "m_count": np.asarray([m_count], dtype=np.int32),
        "pair_ids": np.asarray(pair_ids, dtype=np.int32),
        "ptr": np.asarray(ptr, dtype=np.int64),
        "edge_indices": np.concatenate(edge_blocks).astype(np.uint32, copy=False),
        "initial_sums": np.asarray(initial_sums, dtype=np.float64),
        "denominators": np.asarray(denominators, dtype=np.float64),
    }


def build_control_plan(
    control_pairs: Dict[str, object],
    layout: NetworkLayout,
) -> Dict[str, np.ndarray]:
    """Build indexed synapse blocks for randomly sampled off-trajectory pairs."""
    pre_groups = control_pairs["pre_groups"]
    post_groups = control_pairs["post_groups"]
    transition_ids = np.asarray(control_pairs["transition_ids"], dtype=np.int16)
    replicate_ids = np.asarray(control_pairs["replicate_ids"], dtype=np.int16)
    direction_ids = np.asarray(control_pairs["direction_ids"], dtype=np.int16)
    pre_centers = np.asarray(control_pairs["pre_centers"], dtype=np.int16)
    post_centers = np.asarray(control_pairs["post_centers"], dtype=np.int16)
    displacements = np.asarray(control_pairs["displacements"], dtype=np.int16)

    if not (
        len(pre_groups) == len(post_groups) == len(transition_ids)
        == len(replicate_ids) == len(direction_ids) == len(pre_centers)
        == len(post_centers) == len(displacements)
    ):
        raise ValueError("Random-control metadata lengths do not match")

    pair_ids: List[int] = []
    ptr = [0]
    edge_blocks: List[np.ndarray] = []
    initial_sums: List[float] = []
    denominators: List[float] = []
    kept_transition_ids: List[int] = []
    kept_replicate_ids: List[int] = []
    kept_direction_ids: List[int] = []
    kept_pre_centers: List[np.ndarray] = []
    kept_post_centers: List[np.ndarray] = []
    kept_displacements: List[np.ndarray] = []

    for pair_id, (pre, post) in enumerate(zip(pre_groups, post_groups)):
        edges, offset_idx = _pair_edges(pre, post, layout)
        if edges.size == 0:
            continue
        pair_ids.append(pair_id)
        kept_transition_ids.append(int(transition_ids[pair_id]))
        kept_replicate_ids.append(int(replicate_ids[pair_id]))
        kept_direction_ids.append(int(direction_ids[pair_id]))
        kept_pre_centers.append(pre_centers[pair_id])
        kept_post_centers.append(post_centers[pair_id])
        kept_displacements.append(displacements[pair_id])
        edge_blocks.append(edges)
        ptr.append(ptr[-1] + edges.size)
        initial_sums.append(float(layout.e_initial_saved[offset_idx].sum(dtype=np.float64)))
        denominators.append(float(len(post) * len(pre)))

    if not edge_blocks:
        raise RuntimeError("No connected random off-trajectory control pairs were found")

    return {
        "pair_ids": np.asarray(pair_ids, dtype=np.int32),
        "transition_ids": np.asarray(kept_transition_ids, dtype=np.int16),
        "replicate_ids": np.asarray(kept_replicate_ids, dtype=np.int16),
        "direction_ids": np.asarray(kept_direction_ids, dtype=np.int16),
        "pre_centers": np.asarray(kept_pre_centers, dtype=np.int16),
        "post_centers": np.asarray(kept_post_centers, dtype=np.int16),
        "displacements": np.asarray(kept_displacements, dtype=np.int16),
        "ptr": np.asarray(ptr, dtype=np.int64),
        "edge_indices": np.concatenate(edge_blocks).astype(np.uint32, copy=False),
        "initial_sums": np.asarray(initial_sums, dtype=np.float64),
        "denominators": np.asarray(denominators, dtype=np.float64),
    }


def evaluate_edge_plan(weights: np.ndarray, plan: Dict[str, np.ndarray]) -> np.ndarray:
    edge_indices = plan["edge_indices"]
    ptr = plan["ptr"]
    if edge_indices.size == 0:
        return np.empty(0, dtype=np.float64)
    values = np.asarray(weights[edge_indices], dtype=np.float32)
    sums = np.add.reduceat(values, ptr[:-1], dtype=np.float64)
    return (sums - plan["initial_sums"]) / plan["denominators"]


def evaluate_interaction_matrix(weights: np.ndarray, plan: Dict[str, np.ndarray]) -> np.ndarray:
    values = evaluate_edge_plan(weights, plan)
    m_count = int(plan["m_count"][0])
    matrix = np.zeros((m_count, m_count), dtype=np.float64)
    matrix.flat[plan["pair_ids"]] = values
    return matrix


def _valid_e_post_offsets_for_pre_parity(layout: NetworkLayout, row_parity: int, col_parity: int) -> np.ndarray:
    post_row_parity = (row_parity + layout.e_drow.astype(np.int32)) % 2
    post_col_parity = (col_parity + layout.e_dcol.astype(np.int32)) % 2
    post_inh = (post_row_parity == 1) & (post_col_parity == 1)
    return np.flatnonzero(~post_inh).astype(np.int32)


def evaluate_direction_vector(
    weights: np.ndarray,
    stimulated_pre: np.ndarray,
    layout: NetworkLayout,
    chunk_pre: int = 256,
) -> Dict[str, float]:
    stimulated_pre = np.unique(np.asarray(stimulated_pre, dtype=np.int64))
    if np.any(is_inhibitory(stimulated_pre, layout.grid_size)):
        raise ValueError("stimulated_pre must contain excitatory neurons only")

    weighted_row = 0.0
    weighted_col = 0.0
    positive_mass = 0.0
    n_positive = 0

    rows = stimulated_pre // layout.grid_size
    cols = stimulated_pre % layout.grid_size
    for row_parity, col_parity in ((0, 0), (0, 1), (1, 0)):
        class_mask = (rows % 2 == row_parity) & (cols % 2 == col_parity)
        pre_class = stimulated_pre[class_mask]
        if pre_class.size == 0:
            continue
        offset_idx = _valid_e_post_offsets_for_pre_parity(layout, row_parity, col_parity)
        initial = layout.e_initial_saved[offset_idx].astype(np.float32)
        drow = layout.e_drow[offset_idx].astype(np.float32)
        dcol = layout.e_dcol[offset_idx].astype(np.float32)

        for start in range(0, pre_class.size, chunk_pre):
            pre_chunk = pre_class[start : start + chunk_pre]
            indices = layout.row_ptr[pre_chunk, None] + offset_idx[None, :]
            final = np.asarray(weights[indices], dtype=np.float32)
            delta = final - initial[None, :]
            positive = np.maximum(delta, 0.0)
            mass = float(positive.sum(dtype=np.float64))
            if mass <= 0:
                continue
            weighted_row += float((positive * drow[None, :]).sum(dtype=np.float64))
            weighted_col += float((positive * dcol[None, :]).sum(dtype=np.float64))
            positive_mass += mass
            n_positive += int(np.count_nonzero(positive > 0))

    if positive_mass <= 0:
        return {
            "direction_row": float("nan"),
            "direction_col": float("nan"),
            "direction_magnitude": float("nan"),
            "direction_alignment": float("nan"),
            "direction_angle_deg": float("nan"),
            "positive_weight_mass": 0.0,
            "n_positive_edges": 0,
        }

    v_row = weighted_row / positive_mass
    v_col = weighted_col / positive_mass
    magnitude = math.hypot(v_row, v_col)
    alignment = (v_row + v_col) / (math.sqrt(2.0) * magnitude) if magnitude > 0 else float("nan")
    angle = math.degrees(math.atan2(v_row, v_col))
    return {
        "direction_row": v_row,
        "direction_col": v_col,
        "direction_magnitude": magnitude,
        "direction_alignment": alignment,
        "direction_angle_deg": angle,
        "positive_weight_mass": positive_mass,
        "n_positive_edges": n_positive,
    }


def save_plan_directory(
    output_dir: str,
    interaction_plan: Dict[str, np.ndarray],
    control_plan: Dict[str, np.ndarray],
    metadata: Dict,
) -> None:
    plan_dir = Path(output_dir)
    plan_dir.mkdir(parents=True, exist_ok=True)
    np.savez(plan_dir / "interaction_plan.npz", **interaction_plan)
    np.savez(plan_dir / "control_plan.npz", **control_plan)
    with open(plan_dir / "plan_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def load_plan_directory(output_dir: str) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict]:
    plan_dir = Path(output_dir)
    with np.load(plan_dir / "interaction_plan.npz", allow_pickle=False) as data:
        interaction = {key: data[key] for key in data.files}
    with np.load(plan_dir / "control_plan.npz", allow_pickle=False) as data:
        control = {key: data[key] for key in data.files}
    with open(plan_dir / "plan_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return interaction, control, metadata
