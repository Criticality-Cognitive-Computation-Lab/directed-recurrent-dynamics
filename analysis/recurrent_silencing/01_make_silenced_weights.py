#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import fcntl
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List

from weight_topology import Topology, make_ee_silenced_weights


def parse_ints(raw: str) -> List[int]:
    out: List[int] = []
    for token in str(raw).split(','):
        token = token.strip()
        if not token:
            continue
        if '-' in token:
            a, b = map(int, token.split('-', 1))
            step = 1 if b >= a else -1
            out.extend(range(a, b + step, step))
        else:
            out.append(int(token))
    return list(dict.fromkeys(out))


def atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + '.tmp.', suffix='.json', dir=str(path.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding='utf-8')
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_manifest(path: Path) -> Dict[int, Dict]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
        return {int(row['training_seed']): row for row in raw if 'training_seed' in row}
    except Exception:
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(description='Create/verify E->E-silenced weight files safely.')
    parser.add_argument('--results-root', default=str(Path(__file__).resolve().parents[2] / "results"))
    parser.add_argument('--seeds', default='0-49')
    parser.add_argument('--source-condition', default='Trajectory_trained')
    parser.add_argument('--output-condition', default='Trajectory_trained_EE_silenced')
    parser.add_argument('--lock-file', default='')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--allow-missing-source', action='store_true')
    args = parser.parse_args()

    root = Path(args.results_root)
    lock_path = Path(args.lock_file) if args.lock_file else root / '.locks' / 'ee_silenced_weights.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = root / 'ee_silenced_weight_manifest.json'
    topology = Topology()

    print(f'[LOCK] waiting for {lock_path}', flush=True)
    with lock_path.open('a+', encoding='utf-8') as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        print(f'[LOCK] acquired {lock_path}', flush=True)
        manifest = load_manifest(manifest_path)
        missing: List[str] = []

        for seed in parse_ints(args.seeds):
            source = root / f'Seed{seed}' / args.source_condition / 'Weights_final.bin'
            destination_dir = root / f'Seed{seed}' / args.output_condition
            destination = destination_dir / 'Weights_final.bin'
            if not source.exists() or source.stat().st_size <= 0:
                message = f'missing source weight: {source}'
                if args.allow_missing_source:
                    print(f'[WAIT] {message}', flush=True)
                    missing.append(str(source))
                    continue
                raise FileNotFoundError(message)

            destination_dir.mkdir(parents=True, exist_ok=True)
            # Clean only the legacy fixed-name temporary file left by v2. Unique
            # v2.1 temporary files are managed by make_ee_silenced_weights itself.
            destination.with_suffix(destination.suffix + '.tmp').unlink(missing_ok=True)

            result = make_ee_silenced_weights(
                source,
                destination,
                topology=topology,
                overwrite=args.overwrite,
            )
            if not destination.exists() or destination.stat().st_size != source.stat().st_size:
                raise RuntimeError(f'invalid generated weight file: {destination}')

            metadata = {
                'training_seed': seed,
                'source_weights': str(source),
                'silenced_weights': str(destination),
                'definition': (
                    'All E->E recurrent weights are zero; E->I and all '
                    'inhibitory-presynaptic weights are unchanged.'
                ),
                **result,
            }
            atomic_write_json(destination_dir / 'silencing_metadata.json', metadata)
            manifest[seed] = metadata
            print(f"[DONE] {seed} {destination} ({result['status']})", flush=True)

        atomic_write_json(manifest_path, [manifest[key] for key in sorted(manifest)])
        if missing and not args.allow_missing_source:
            raise RuntimeError(f'{len(missing)} source weight files were missing')
        print(f'[LOCK] releasing {lock_path}', flush=True)


if __name__ == '__main__':
    main()
