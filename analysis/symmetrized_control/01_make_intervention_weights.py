#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from weight_symmetry import reciprocal_error, transform_weight_variants


def parse_ints(raw):
    out = []
    for token in raw.split(","):
        token = token.strip()
        if "-" in token:
            a, b = map(int, token.split("-", 1))
            out.extend(range(a, b + (1 if b >= a else -1), 1 if b >= a else -1))
        elif token:
            out.append(int(token))
    return list(dict.fromkeys(out))


def process_seed(seed, root, source_condition, overwrite, validation_pairs, block_size):
    src = root / f"Seed{seed}" / source_condition / "Weights_final.bin"
    if not src.exists():
        return {"seed": seed, "missing": str(src), "rows": []}
    sym = root / f"Seed{seed}" / "Trajectory_symmetrized" / "Weights_final.bin"
    rev = root / f"Seed{seed}" / "Trajectory_reversed" / "Weights_final.bin"
    source_error = reciprocal_error(src, validation_pairs, seed)
    results = transform_weight_variants(
        src, sym, rev, overwrite=overwrite, block_size=block_size
    )
    rows = []
    for mode, condition, dst in (
        ("symmetrized", "Trajectory_symmetrized", sym),
        ("reversed", "Trajectory_reversed", rev),
    ):
        error = reciprocal_error(dst, validation_pairs, seed)
        meta = {"training_seed": seed, "source": str(src), "condition": condition,
                "source_reciprocal_mae": source_error,
                "output_reciprocal_mae": error, **results[mode]}
        (dst.parent / "symmetry_metadata.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        rows.append(meta)
    return {"seed": seed, "missing": None, "rows": rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2] / "results"),
                   help="Directory containing Seed*/")
    p.add_argument("--seeds", default="0-19")
    p.add_argument("--source-condition", default="Trajectory_trained")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--validation-pairs", type=int, default=100_000)
    p.add_argument("--block-size", type=int, default=64,
                   help="Presynaptic rows per NumPy block (controls peak memory)")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    root = Path(args.results_root)
    if not root.is_dir():
        raise FileNotFoundError(f"results root does not exist: {root}")
    manifest = []
    missing_sources = []
    seeds = parse_ints(args.seeds)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as pool:
        futures = [
            pool.submit(process_seed, seed, root, args.source_condition, args.overwrite,
                        args.validation_pairs, args.block_size)
            for seed in seeds
        ]
        for future in as_completed(futures):
            result = future.result()
            if result["missing"]:
                print(f"[WAIT] missing {result['missing']}", flush=True)
                missing_sources.append(Path(result["missing"]))
            else:
                manifest.extend(result["rows"])
                print(f"[DONE] Seed{result['seed']} both variants", flush=True)
    if not manifest:
        example = missing_sources[0] if missing_sources else root / "Seed0" / args.source_condition / "Weights_final.bin"
        raise FileNotFoundError(
            f"No trained weights were found. Expected paths like {example}. "
            "Check --results-root and --source-condition."
        )
    out = root / "symmetrized_weight_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] {out}")


if __name__ == "__main__":
    main()
