#!/usr/bin/env python3
"""
Step 1: MentalPong DMFC data structure inspection and QC.

Run from the MentalPong repository root, e.g.:

cd ../data/MentalPong
python check_data.py --data_dir data --out_dir qc

"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

import sys, types
import pandas.core.indexes.base as base

mod = types.ModuleType("pandas.core.indexes.numeric")
mod.Index = base.Index
mod.Int64Index = base.Index
mod.UInt64Index = base.Index
mod.Float64Index = base.Index
sys.modules["pandas.core.indexes.numeric"] = mod

try:
    import scipy.io as sio
except Exception:
    sio = None


def describe_array(x: Any) -> Dict[str, Any]:
    arr = np.asarray(x)
    out: Dict[str, Any] = {
        "type": type(x).__name__,
        "dtype": str(arr.dtype),
        "shape": tuple(arr.shape),
        "size": int(arr.size),
    }
    if arr.size > 0 and np.issubdtype(arr.dtype, np.number):
        finite = np.isfinite(arr)
        out.update(
            {
                "finite_frac": float(finite.mean()),
                "nan_count": int(np.isnan(arr).sum()),
                "min": float(np.nanmin(arr)) if finite.any() else None,
                "max": float(np.nanmax(arr)) if finite.any() else None,
                "mean": float(np.nanmean(arr)) if finite.any() else None,
                "std": float(np.nanstd(arr)) if finite.any() else None,
            }
        )
    return out


def summarize_obj(obj: Any, prefix: str = "", max_depth: int = 5) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if max_depth < 0:
        return rows

    if isinstance(obj, dict):
        rows.append({"path": prefix or "/", "type": "dict", "n_keys": len(obj)})
        for k, v in obj.items():
            rows.extend(summarize_obj(v, f"{prefix}/{k}", max_depth - 1))
    elif isinstance(obj, (list, tuple)):
        rows.append({"path": prefix or "/", "type": type(obj).__name__, "len": len(obj)})
        for i, v in enumerate(obj[:20]):
            rows.extend(summarize_obj(v, f"{prefix}[{i}]", max_depth - 1))
        if len(obj) > 20:
            rows.append({"path": f"{prefix}[...]", "type": "truncated", "remaining": len(obj) - 20})
    elif isinstance(obj, (np.ndarray, pd.DataFrame, pd.Series)):
        if isinstance(obj, pd.DataFrame):
            rows.append(
                {
                    "path": prefix or "/",
                    "type": "DataFrame",
                    "shape": obj.shape,
                    "columns": list(map(str, obj.columns[:30])),
                }
            )
        elif isinstance(obj, pd.Series):
            rows.append({"path": prefix or "/", "type": "Series", "shape": obj.shape, "name": str(obj.name)})
        else:
            rows.append({"path": prefix or "/", **describe_array(obj)})
    else:
        rows.append({"path": prefix or "/", "type": type(obj).__name__, "repr": repr(obj)[:200]})
    return rows


def load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def safe_write_json(path: Path, obj: Any) -> None:
    def default(o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)

    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=default))


def inspect_file(path: Path, out_dir: Path) -> None:
    print(f"\n=== Inspecting {path.name} ===")
    suffix = path.suffix.lower()
    rows: List[Dict[str, Any]] = []

    try:
        if suffix == ".pkl":
            obj = load_pickle(path)
            rows = summarize_obj(obj, max_depth=6)
        elif suffix == ".mat":
            if sio is None:
                rows = [{"path": "/", "type": "error", "repr": "scipy not available"}]
            else:
                mat = sio.loadmat(path, simplify_cells=True)
                mat = {k: v for k, v in mat.items() if not k.startswith("__")}
                rows = summarize_obj(mat, max_depth=5)
        elif suffix == ".xlsx":
            xls = pd.ExcelFile(path)
            rows = [{"path": "/", "type": "ExcelFile", "sheets": xls.sheet_names}]
            for sheet in xls.sheet_names:
                df = pd.read_excel(path, sheet_name=sheet, nrows=5)
                rows.append({"path": f"/{sheet}", "type": "sheet_preview", "shape_first5": df.shape, "columns": list(map(str, df.columns))})
        else:
            rows = [{"path": "/", "type": "skipped", "repr": f"Unsupported suffix {suffix}"}]
    except Exception as e:
        rows = [{"path": "/", "type": "error", "repr": repr(e)}]

    df = pd.DataFrame(rows)
    csv_path = out_dir / f"{path.stem}_structure.csv"
    json_path = out_dir / f"{path.stem}_structure.json"
    df.to_csv(csv_path, index=False)
    safe_write_json(json_path, rows)
    print(df.head(40).to_string(index=False))
    print(f"Saved: {csv_path}")


def find_candidate_arrays(path: Path, out_dir: Path) -> None:
    """For main dataset pickle files, list all numeric arrays with likely neural/behavior shapes."""
    try:
        obj = load_pickle(path)
    except Exception as e:
        print(f"Could not load {path}: {e}")
        return

    rows = []

    def walk(o: Any, p: str = "") -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{p}/{k}")
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o[:50]):
                walk(v, f"{p}[{i}]")
        elif isinstance(o, np.ndarray):
            if o.ndim >= 2 and np.issubdtype(o.dtype, np.number):
                d = describe_array(o)
                rows.append({"path": p, **d})
        elif isinstance(o, pd.DataFrame):
            rows.append({"path": p, "type": "DataFrame", "shape": o.shape, "columns": list(map(str, o.columns[:50]))})

    walk(obj)
    df = pd.DataFrame(rows).sort_values(by=["size"], ascending=False) if rows else pd.DataFrame()
    out = out_dir / f"{path.stem}_candidate_numeric_arrays.csv"
    df.to_csv(out, index=False)
    print(f"Candidate arrays saved: {out}")
    if not df.empty:
        print(df.head(50).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--out_dir", type=Path, default=Path("pre_checks"))
    parser.add_argument("--main_only", action="store_true", help="Only inspect main all/per-monkey dataset files")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.main_only:
        files = [
            args.data_dir / "all_hand_dmfc_dataset_50ms.pkl",
            args.data_dir / "perle_hand_dmfc_dataset_50ms.pkl",
            args.data_dir / "mahler_hand_dmfc_dataset_50ms.pkl",
            args.data_dir / "random_dataset_50ms.pkl",
        ]
    else:
        files = sorted(args.data_dir.glob("*.pkl")) + sorted(args.data_dir.glob("*.mat")) + sorted(args.data_dir.glob("*.xlsx"))

    files = [p for p in files if p.exists()]
    print(f"Found {len(files)} files")
    for p in files:
        inspect_file(p, args.out_dir)
        if p.name.endswith("dataset_50ms.pkl"):
            find_candidate_arrays(p, args.out_dir)

    print("\nDone. Next: inspect the *_candidate_numeric_arrays.csv files to identify neural, behavior, epoch, and condition axes.")


if __name__ == "__main__":
    main()
