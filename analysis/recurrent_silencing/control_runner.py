from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Dict, Tuple

from control_analysis_utils import validate_control_output


def tag_float(value: float) -> str:
    return f"{float(value):.8g}".replace(".", "p").replace("-", "m")


def output_paths(root: Path, suffix: str = "") -> Tuple[Path, Path]:
    directory = root / "control_data"
    return directory / f"summary{suffix}.pt", directory / f"Spikes{suffix}.bin"


def run_control_trial(
    *,
    python: str,
    control_main: str,
    sim_dir: str,
    gpu: str,
    out_root: Path,
    log_path: Path,
    sim_seed: int,
    prefix: int,
    full_weights: Path,
    silenced_weights: Path | None,
    mode: str,
    drive_mean_e: float,
    drive_mean_i: float,
    drive_log_sigma: float,
    suffix: str = "",
    overwrite: bool = False,
) -> str:
    summary, spikes = output_paths(out_root, suffix)
    valid, reason = validate_control_output(
        summary,
        spikes,
        expected_seed=sim_seed,
        expected_prefix=prefix,
        expected_mode=mode,
        expected_drive_mean_e=drive_mean_e,
        expected_drive_mean_i=drive_mean_i,
        expected_drive_log_sigma=drive_log_sigma,
    )
    if valid and not overwrite:
        return "skip"

    cmd = [
        python,
        str(Path(control_main).resolve()),
        "--root", str(out_root),
        "--name", "control_data",
        "--suffix", suffix,
        "--seed", str(sim_seed),
        "--input", f"prefix{prefix}",
        "--rounds", "1",
        "--init-weights", str(full_weights),
        "--ee-silence-mode", mode,
        "--drive-mean-e", str(float(drive_mean_e)),
        "--drive-mean-i", str(float(drive_mean_i)),
        "--drive-log-sigma", str(float(drive_log_sigma)),
        "--phase-dur", "20",
        "--amp", "20",
        "--rad", "6",
        "--bounds", "0.1,0.9",
        "--speed", "0.15",
    ]
    if mode != "none":
        if silenced_weights is None:
            raise ValueError("silenced weights required for silenced mode")
        cmd.extend(["--silenced-weights", str(silenced_weights)])
    if overwrite or reason != "complete":
        cmd.append("--overwrite")

    out_root.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["SIM_DIR"] = str(sim_dir)
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env, check=False)
    if process.returncode != 0:
        raise RuntimeError(f"trial failed; see {log_path}")

    valid, reason = validate_control_output(
        summary,
        spikes,
        expected_seed=sim_seed,
        expected_prefix=prefix,
        expected_mode=mode,
        expected_drive_mean_e=drive_mean_e,
        expected_drive_mean_i=drive_mean_i,
        expected_drive_log_sigma=drive_log_sigma,
    )
    if not valid:
        raise RuntimeError(f"invalid output {summary}: {reason}")
    return "done"
