#!/usr/bin/env python3
"""Compute trajectory-specific recurrent-weight structure from final fp16 weight files.

The analysis reproduces the CUDA CSR ordering, calls the supplied input_gen.py to obtain
trajectory populations P_m, reconstructs the raw E->E weights analytically, samples local
direction-balanced off-trajectory controls, and compares Trajectory_trained with
Plasticity_only for matched seeds.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from structure_utils import (
    build_control_plan,
    build_interaction_plan,
    build_network_layout,
    sample_random_off_trajectory_pairs,
    condition_paths,
    discover_complete_seeds,
    evaluate_edge_plan,
    evaluate_direction_vector,
    evaluate_interaction_matrix,
    generate_trajectory_populations,
    load_plan_directory,
    load_summary,
    open_weight_memmap,
    parse_seed_spec,
    save_plan_directory,
)


DEFAULT_CONDITIONS = "Plasticity_only,Trajectory_trained"
CONFIG_KEYS = ("grid_size", "n_neurons", "DE", "DI", "SigmaE", "SigmaI", "WE", "WI", "is_pbc")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2] / "results"))
    p.add_argument("--seeds", default="0-49", help="Comma/range list or auto")
    p.add_argument("--conditions", default=DEFAULT_CONDITIONS)
    p.add_argument("--trained-condition", default="Trajectory_trained")
    p.add_argument("--control-condition", default="Plasticity_only")
    p.add_argument("--output-dir", default=None)

    # Exact trajectory parameters used in the supplied final simulations.
    p.add_argument("--phase-duration", type=int, default=20, help="Simulation steps per stimulus position")
    p.add_argument("--radius", type=float, default=6.0)
    p.add_argument("--amplitude", type=float, default=20.0)
    p.add_argument("--bounds", default="0.1,0.9")
    p.add_argument("--speed", type=float, default=0.15, help="Lattice units per simulation step")

    p.add_argument("--controls-per-transition", type=int, default=4,
                   help="Direction-balanced off-trajectory pairs per trained transition; must be a multiple of the orientation count")
    p.add_argument("--control-selection-seed", type=int, default=20260715)
    p.add_argument("--direction-chunk-pre", type=int, default=256)
    p.add_argument("--rebuild-plan", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="Recompute completed seed files")
    return p.parse_args()


def _parse_bounds(raw: str) -> Tuple[float, float]:
    values = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if len(values) != 2 or not values[0] < values[1]:
        raise ValueError("--bounds must contain two increasing comma-separated numbers")
    return values[0], values[1]


def _config_from_summary(path: str) -> Dict:
    summary = load_summary(path)
    config = summary.get("config")
    if not isinstance(config, dict):
        raise KeyError(f"No config dictionary in {path}")
    return config


def _validate_configs(results_root: str, seeds: List[int], conditions: List[str]) -> Dict:
    reference_path = condition_paths(results_root, seeds[0], conditions[0])["summary"]
    reference = _config_from_summary(reference_path)
    mismatches = []
    for seed in seeds:
        for condition in conditions:
            path = condition_paths(results_root, seed, condition)["summary"]
            config = _config_from_summary(path)
            for key in CONFIG_KEYS:
                if config.get(key) != reference.get(key):
                    mismatches.append((seed, condition, key, reference.get(key), config.get(key)))
    if mismatches:
        preview = "\n".join(str(x) for x in mismatches[:10])
        raise ValueError(f"Network configurations differ across matched files:\n{preview}")
    return reference


def _flatten_groups(groups: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    ptr = [0]
    blocks = []
    for group in groups:
        blocks.append(np.asarray(group, dtype=np.int32))
        ptr.append(ptr[-1] + len(group))
    return np.asarray(ptr, dtype=np.int64), np.concatenate(blocks).astype(np.int32, copy=False)


def _plan_metadata(
    args: argparse.Namespace,
    config: Dict,
    centers: np.ndarray,
    control_pairs: Dict[str, object],
) -> Dict:
    return {
        "grid_size": int(config.get("grid_size", 250)),
        "DE": float(config["DE"]),
        "DI": float(config["DI"]),
        "SigmaE": float(config["SigmaE"]),
        "SigmaI": float(config["SigmaI"]),
        "WE": float(config["WE"]),
        "WI": float(config["WI"]),
        "is_pbc": bool(config.get("is_pbc", True)),
        "phase_duration": int(args.phase_duration),
        "radius": float(args.radius),
        "amplitude": float(args.amplitude),
        "bounds": list(_parse_bounds(args.bounds)),
        "speed": float(args.speed),
        "centers": centers.astype(int).tolist(),
        "control_mode": "random_local_direction_balanced_distance_matched",
        "controls_per_transition": int(args.controls_per_transition),
        "control_selection_seed": int(args.control_selection_seed),
        "control_pre_centers": np.asarray(control_pairs["pre_centers"], dtype=int).tolist(),
        "control_post_centers": np.asarray(control_pairs["post_centers"], dtype=int).tolist(),
        "control_transition_ids": np.asarray(control_pairs["transition_ids"], dtype=int).tolist(),
        "control_direction_ids": np.asarray(control_pairs["direction_ids"], dtype=int).tolist(),
        "control_displacements": np.asarray(control_pairs["displacements"], dtype=int).tolist(),
        "control_orientations": np.asarray(control_pairs["orientations"], dtype=int).tolist(),
    }


def _metadata_matches(old: Dict, new: Dict) -> bool:
    keys = (
        "grid_size", "DE", "DI", "SigmaE", "SigmaI", "WE", "WI", "is_pbc",
        "phase_duration", "radius", "amplitude", "bounds", "speed", "centers",
        "control_mode", "controls_per_transition", "control_selection_seed",
        "control_pre_centers", "control_post_centers", "control_transition_ids",
        "control_direction_ids", "control_displacements", "control_orientations",
    )
    return all(old.get(key) == new.get(key) for key in keys)


def _build_or_load_plans(
    args: argparse.Namespace,
    output_dir: Path,
    config: Dict,
    groups: List[np.ndarray],
    centers: np.ndarray,
    control_pairs: Dict[str, object],
    layout,
):
    plan_dir = output_dir / "plan"
    new_metadata = _plan_metadata(args, config, centers, control_pairs)
    files_exist = all((plan_dir / name).exists() for name in (
        "interaction_plan.npz", "control_plan.npz", "plan_metadata.json"
    ))
    if files_exist and not args.rebuild_plan:
        interaction, control, old_metadata = load_plan_directory(str(plan_dir))
        if not _metadata_matches(old_metadata, new_metadata):
            raise RuntimeError(
                "Cached structural plan does not match the requested network/trajectory parameters. "
                "Rerun with --rebuild-plan."
            )
        print(f"[PLAN] Loaded cached plans from {plan_dir}", flush=True)
        return interaction, control

    print("[PLAN] Building trajectory-population interaction plan...", flush=True)
    interaction = build_interaction_plan(groups, centers, layout)
    print(
        f"[PLAN] Interaction plan: {len(interaction['pair_ids'])} connected population pairs, "
        f"{len(interaction['edge_indices']):,} indexed synapses",
        flush=True,
    )
    print("[PLAN] Building direction-balanced, distance-matched off-trajectory control plan...", flush=True)
    control = build_control_plan(control_pairs, layout)
    print(
        f"[PLAN] Control plan: {len(control['pair_ids'])} transition controls, "
        f"{len(control['edge_indices']):,} indexed synapses",
        flush=True,
    )
    save_plan_directory(str(plan_dir), interaction, control, new_metadata)
    return interaction, control


def _initial_interaction_matrix(plan: Dict[str, np.ndarray]) -> np.ndarray:
    """Return the absolute initial P_post x P_pre interaction matrix.

    The existing structural metrics are expressed as final-minus-initial changes.
    This helper reconstructs the absolute initial matrix from the indexed plan so
    the figure can show before, after, and delta matrices without ambiguity.
    """
    m_count = int(plan["m_count"][0])
    matrix = np.zeros((m_count, m_count), dtype=np.float64)
    values = plan["initial_sums"] / plan["denominators"]
    matrix.flat[plan["pair_ids"]] = values
    return matrix


def _compute_condition(
    weight_path: str,
    interaction_plan: Dict[str, np.ndarray],
    control_plan: Dict[str, np.ndarray],
    groups: List[np.ndarray],
    layout,
    direction_chunk_pre: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    weights = open_weight_memmap(weight_path, layout)
    matrix = evaluate_interaction_matrix(weights, interaction_plan)
    control_values = evaluate_edge_plan(weights, control_plan)
    stimulated_union = np.unique(np.concatenate(groups)).astype(np.int32)
    direction = evaluate_direction_vector(
        weights,
        stimulated_pre=stimulated_union,
        layout=layout,
        chunk_pre=direction_chunk_pre,
    )
    del weights
    return matrix, control_values, direction


def _off_path_direction_summary(
    control_values: np.ndarray,
    control_plan: Dict[str, np.ndarray],
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """Summarize residual directional bias in the balanced control set."""
    values = np.asarray(control_values, dtype=np.float64)
    displacements = np.asarray(control_plan["displacements"], dtype=np.float64)
    norms = np.linalg.norm(displacements, axis=1)
    valid = np.isfinite(values) & (norms > 0)
    if not np.any(valid):
        summary = {
            "off_path_vector_row_uS": float("nan"),
            "off_path_vector_col_uS": float("nan"),
            "off_path_vector_magnitude_uS": float("nan"),
        }
        return summary, []
    unit = displacements[valid] / norms[valid, None]
    vector = np.mean(values[valid, None] * unit, axis=0)
    summary = {
        "off_path_vector_row_uS": float(vector[0]),
        "off_path_vector_col_uS": float(vector[1]),
        "off_path_vector_magnitude_uS": float(np.linalg.norm(vector)),
    }
    direction_rows: List[Dict[str, float]] = []
    disp_valid = displacements[valid].astype(np.int16)
    val_valid = values[valid]
    for displacement in np.unique(disp_valid, axis=0):
        mask = np.all(disp_valid == displacement, axis=1)
        direction_rows.append({
            "drow": int(displacement[0]),
            "dcol": int(displacement[1]),
            "n_pairs": int(mask.sum()),
            "mean_change_uS": float(np.mean(val_valid[mask])),
            "median_change_uS": float(np.median(val_valid[mask])),
        })
    return summary, direction_rows


def main() -> None:
    args = parse_args()
    conditions = [x.strip() for x in args.conditions.split(",") if x.strip()]
    if args.trained_condition not in conditions or args.control_condition not in conditions:
        raise ValueError("Both --trained-condition and --control-condition must be included in --conditions")

    requested = parse_seed_spec(args.seeds)
    complete = discover_complete_seeds(args.results_root, conditions)
    if requested:
        missing = [seed for seed in requested if seed not in complete]
        if missing:
            raise FileNotFoundError(
                f"Missing summary.pt or Weights_final.bin for matched conditions in seeds: {missing}"
            )
        seeds = requested
    else:
        seeds = complete
    if not seeds:
        raise RuntimeError("No complete matched seeds were found")

    output_dir = Path(args.output_dir or os.path.join(args.results_root, "structure_analysis"))
    output_dir.mkdir(parents=True, exist_ok=True)
    per_seed_dir = output_dir / "per_seed"
    per_seed_dir.mkdir(exist_ok=True)

    config = _validate_configs(args.results_root, seeds, conditions)
    layout = build_network_layout(config, match_saved_precision=True)
    print(
        f"[CONFIG] grid={layout.grid_size}x{layout.grid_size}, E offsets={len(layout.e_drow):,}, "
        f"total edges={layout.n_edges:,}",
        flush=True,
    )

    bounds = _parse_bounds(args.bounds)
    trajectory = generate_trajectory_populations(
        grid_size=layout.grid_size,
        phase_duration=args.phase_duration,
        radius=args.radius,
        amplitude=args.amplitude,
        bounds=bounds,
        speed=args.speed,
    )
    groups: List[np.ndarray] = trajectory["groups"]  # type: ignore[assignment]
    centers: np.ndarray = trajectory["centers"]  # type: ignore[assignment]
    generated_input_cycle = int(trajectory["input_cycle"])
    reference_input_cycle = int(config.get("input_cycle", generated_input_cycle))
    if generated_input_cycle != reference_input_cycle:
        raise ValueError(
            f"input_gen produced input_cycle={generated_input_cycle}, but summary.pt records "
            f"input_cycle={reference_input_cycle}. Check phase duration, speed, radius, and bounds."
        )
    print(
        f"[POPULATIONS] M={len(groups)}, input_cycle={generated_input_cycle} steps, "
        f"group size range={min(map(len, groups))}-{max(map(len, groups))} excitatory neurons",
        flush=True,
    )

    control_pairs = sample_random_off_trajectory_pairs(
        groups=groups,
        centers=centers,
        grid_size=layout.grid_size,
        radius=args.radius,
        controls_per_transition=args.controls_per_transition,
        selection_seed=args.control_selection_seed,
    )
    print(
        f"[CONTROLS] Sampled {len(control_pairs['transition_ids'])} direction-balanced local pairs "
        f"({args.controls_per_transition} per trained transition), orientations="
        f"{np.asarray(control_pairs['orientations']).tolist()}, vector sum="
        f"{np.asarray(control_pairs['displacements']).sum(axis=0).tolist()}",
        flush=True,
    )

    group_ptr, group_neurons = _flatten_groups(groups)
    np.savez(
        output_dir / "trajectory_populations.npz",
        group_ptr=group_ptr,
        group_neurons=group_neurons,
        centers=centers,
        phase_ends=trajectory["phase_ends"],
        control_pre_centers=np.asarray(control_pairs["pre_centers"], dtype=np.int16),
        control_post_centers=np.asarray(control_pairs["post_centers"], dtype=np.int16),
        control_transition_ids=np.asarray(control_pairs["transition_ids"], dtype=np.int16),
        control_replicate_ids=np.asarray(control_pairs["replicate_ids"], dtype=np.int16),
        control_direction_ids=np.asarray(control_pairs["direction_ids"], dtype=np.int16),
        control_displacements=np.asarray(control_pairs["displacements"], dtype=np.int16),
        control_orientations=np.asarray(control_pairs["orientations"], dtype=np.int16),
    )

    interaction_plan, control_plan = _build_or_load_plans(
        args, output_dir, config, groups, centers, control_pairs, layout
    )

    initial_matrix = _initial_interaction_matrix(interaction_plan).astype(np.float32)
    interaction_support = np.zeros_like(initial_matrix, dtype=bool)
    interaction_support.flat[interaction_plan["pair_ids"]] = True

    all_rows: List[Dict] = []
    control_direction_rows: List[Dict] = []
    # `matrices_by_condition` remains the delta matrix collection for backwards compatibility.
    matrices_by_condition: Dict[str, List[np.ndarray]] = {condition: [] for condition in conditions}
    final_matrices_by_condition: Dict[str, List[np.ndarray]] = {condition: [] for condition in conditions}
    controls_by_condition: Dict[str, List[np.ndarray]] = {condition: [] for condition in conditions}

    for seed_index, seed in enumerate(seeds, start=1):
        seed_file = per_seed_dir / f"seed_{seed}.npz"
        if seed_file.exists() and not args.overwrite:
            with np.load(seed_file, allow_pickle=False) as data:
                seed_rows = json.loads(str(data["rows_json"].item()))
                for condition in conditions:
                    delta_matrix = data[f"matrix__{condition}"].astype(np.float32)
                    matrices_by_condition[condition].append(delta_matrix)
                    if f"final_matrix__{condition}" in data.files:
                        final_matrix = data[f"final_matrix__{condition}"].astype(np.float32)
                    else:
                        final_matrix = initial_matrix + delta_matrix
                    final_matrices_by_condition[condition].append(final_matrix)
                    cached_controls = data[f"controls__{condition}"]
                    controls_by_condition[condition].append(cached_controls)
                    _, per_direction = _off_path_direction_summary(cached_controls, control_plan)
                    for direction_row in per_direction:
                        control_direction_rows.append({"seed": seed, "condition": condition, **direction_row})
                all_rows.extend(seed_rows)
            print(f"[SKIP {seed_index}/{len(seeds)}] Seed {seed}: loaded completed result", flush=True)
            continue

        print(f"[SEED {seed_index}/{len(seeds)}] Seed {seed}", flush=True)
        save_payload: Dict[str, np.ndarray] = {}
        seed_rows: List[Dict] = []
        for condition in conditions:
            paths = condition_paths(args.results_root, seed, condition)
            print(f"  [RUN] {condition}: {paths['weights']}", flush=True)
            matrix, control_values, direction = _compute_condition(
                paths["weights"],
                interaction_plan,
                control_plan,
                groups,
                layout,
                args.direction_chunk_pre,
            )
            forward = float(np.mean(matrix[np.arange(1, len(groups)), np.arange(len(groups) - 1)]))
            reverse = float(np.mean(matrix[np.arange(len(groups) - 1), np.arange(1, len(groups))]))
            off_path = float(np.mean(control_values))
            within = float(np.mean(np.diag(matrix)))
            off_direction, per_direction = _off_path_direction_summary(control_values, control_plan)
            for direction_row in per_direction:
                control_direction_rows.append({"seed": seed, "condition": condition, **direction_row})

            row = {
                "seed": seed,
                "condition": condition,
                "forward_change_uS": forward,
                "reverse_change_uS": reverse,
                "off_path_change_uS": off_path,
                "within_population_change_uS": within,
                **off_direction,
                **direction,
            }
            seed_rows.append(row)
            all_rows.append(row)
            delta_matrix = matrix.astype(np.float32)
            final_matrix = (initial_matrix + delta_matrix).astype(np.float32)
            matrices_by_condition[condition].append(delta_matrix)
            final_matrices_by_condition[condition].append(final_matrix)
            controls_by_condition[condition].append(control_values.astype(np.float32))
            # Keep the legacy key and add explicit names for unambiguous downstream use.
            save_payload[f"matrix__{condition}"] = delta_matrix
            save_payload[f"delta_matrix__{condition}"] = delta_matrix
            save_payload[f"final_matrix__{condition}"] = final_matrix
            save_payload[f"controls__{condition}"] = control_values.astype(np.float32)
            print(
                f"    forward={forward * 1e3:+.4f} nS, reverse={reverse * 1e3:+.4f} nS, "
                f"off-path={off_path * 1e3:+.4f} nS, A_W={direction['direction_alignment']:+.3f}",
                flush=True,
            )

        save_payload["initial_matrix"] = initial_matrix
        save_payload["interaction_support"] = interaction_support.astype(np.uint8)
        save_payload["rows_json"] = np.asarray(json.dumps(seed_rows))
        np.savez_compressed(seed_file, **save_payload)

    metrics = pd.DataFrame(all_rows).sort_values(["seed", "condition"]).reset_index(drop=True)
    metrics.to_csv(output_dir / "structure_metrics.csv", index=False)
    pd.DataFrame(control_direction_rows).sort_values(
        ["seed", "condition", "drow", "dcol"]
    ).to_csv(output_dir / "control_direction_metrics.csv", index=False)

    aggregate_payload: Dict[str, np.ndarray] = {
        "seeds": np.asarray(seeds, dtype=np.int32),
        "conditions": np.asarray(conditions),
        "centers": centers,
        "control_pre_centers": np.asarray(control_pairs["pre_centers"], dtype=np.int16),
        "control_post_centers": np.asarray(control_pairs["post_centers"], dtype=np.int16),
        "control_transition_ids": np.asarray(control_pairs["transition_ids"], dtype=np.int16),
        "control_replicate_ids": np.asarray(control_pairs["replicate_ids"], dtype=np.int16),
        "control_direction_ids": np.asarray(control_pairs["direction_ids"], dtype=np.int16),
        "control_displacements": np.asarray(control_pairs["displacements"], dtype=np.int16),
        "control_orientations": np.asarray(control_pairs["orientations"], dtype=np.int16),
        "initial_matrix": initial_matrix.astype(np.float32),
        "interaction_support": interaction_support.astype(np.uint8),
    }
    for condition in conditions:
        delta_stack = np.stack(matrices_by_condition[condition]).astype(np.float32)
        final_stack = np.stack(final_matrices_by_condition[condition]).astype(np.float32)
        # Legacy key remains delta for compatibility with earlier scripts.
        aggregate_payload[f"matrices__{condition}"] = delta_stack
        aggregate_payload[f"delta_matrices__{condition}"] = delta_stack
        aggregate_payload[f"final_matrices__{condition}"] = final_stack
        aggregate_payload[f"controls__{condition}"] = np.stack(controls_by_condition[condition]).astype(np.float32)
    np.savez_compressed(output_dir / "structure_arrays.npz", **aggregate_payload)

    run_metadata = {
        "results_root": os.path.abspath(args.results_root),
        "seeds": seeds,
        "conditions": conditions,
        "trained_condition": args.trained_condition,
        "control_condition": args.control_condition,
        "trajectory": _plan_metadata(args, config, centers, control_pairs),
        "weight_precision": "float16 saved files; raw weights reconstructed and quantized to float16 before subtraction",
    }
    with open(output_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(run_metadata, f, indent=2)

    print(f"[DONE] Wrote {output_dir / 'structure_metrics.csv'}", flush=True)
    print(f"[DONE] Wrote {output_dir / 'structure_arrays.npz'}", flush=True)


if __name__ == "__main__":
    main()
