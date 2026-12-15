#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import json
from pathlib import Path

from weight_topology import Topology, make_distance_matched_shuffle, sampled_direction_metrics


def parse_ints(raw: str):
    out = []
    for token in raw.split(','):
        token = token.strip()
        if not token:
            continue
        if '-' in token:
            a, b = [int(x) for x in token.split('-', 1)]
            out.extend(range(a, b + (1 if b >= a else -1), 1 if b >= a else -1))
        else:
            out.append(int(token))
    return list(dict.fromkeys(out))


def main():
    p = argparse.ArgumentParser(description='Create exact-distance, within-neuron E->E shuffled trained weights.')
    p.add_argument('--results-root', default=str(Path(__file__).resolve().parents[2] / "results"))
    p.add_argument('--seeds', default='0-49')
    p.add_argument('--source-condition', default='Trajectory_trained')
    p.add_argument('--output-condition', default='Trajectory_shuffled')
    p.add_argument('--base-shuffle-seed', type=int, default=20260719)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--validate-sample-presynaptic', type=int, default=2000)
    args = p.parse_args()

    root = Path(args.results_root)
    topo = Topology()
    rows = []
    for seed in parse_ints(args.seeds):
        src = root / f'Seed{seed}' / args.source_condition / 'Weights_final.bin'
        dst_dir = root / f'Seed{seed}' / args.output_condition
        dst = dst_dir / 'Weights_final.bin'
        if not src.exists():
            print(f'[WAIT] missing {src}', flush=True)
            continue
        result = make_distance_matched_shuffle(
            src,
            dst,
            topology=topo,
            seed=args.base_shuffle_seed + seed * 1009,
            overwrite=args.overwrite,
        )
        intact = sampled_direction_metrics(
            src, topology=topo, sample_presynaptic=args.validate_sample_presynaptic, seed=seed + 11
        )
        shuffled = sampled_direction_metrics(
            dst, topology=topo, sample_presynaptic=args.validate_sample_presynaptic, seed=seed + 11
        )
        meta = {
            'training_seed': seed,
            'source_condition': args.source_condition,
            'output_condition': args.output_condition,
            'source_weights': str(src),
            'shuffled_weights': str(dst),
            'shuffle_seed': args.base_shuffle_seed + seed * 1009,
            'shuffle_definition': (
                'For each excitatory presynaptic neuron, E->E fp16 weights were independently '
                'permuted among postsynaptic targets at identical lattice distance. E->I and all '
                'inhibitory-presynaptic weights were unchanged.'
            ),
            'intact_direction_metrics': intact,
            'shuffled_direction_metrics': shuffled,
            **result,
        }
        dst_dir.mkdir(parents=True, exist_ok=True)
        (dst_dir / 'shuffle_metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        rows.append(meta)
        print(
            f"[DONE] Seed{seed}: alignment {intact['direction_alignment']:.3f} -> "
            f"{shuffled['direction_alignment']:.3f}; {dst}",
            flush=True,
        )
    (root / 'shuffle_weight_manifest.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print(f'[DONE] manifest: {root / "shuffle_weight_manifest.json"}')


if __name__ == '__main__':
    main()
