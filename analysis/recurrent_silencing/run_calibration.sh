#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${SCRIPT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
SIM_DIR="${SIM_DIR:-${REPO_ROOT}/simulation}"
RESULTS_ROOT="${RESULTS_ROOT:-${REPO_ROOT}/results}"
OUT_DIR="${OUT_DIR:-${RESULTS_ROOT}/post_offset_silencing_v3}"

SEEDS="${SEEDS:-0-49}"
PREFIX="${PREFIX:-2}"
CALIBRATION_REPLAYS="${CALIBRATION_REPLAYS:-10020-10023}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5}"
DRIVE_LOG_SIGMA="${DRIVE_LOG_SIGMA:-0.5}"
INITIAL_MEAN_E="${INITIAL_MEAN_E:-10.5}"
INITIAL_MEAN_I="${INITIAL_MEAN_I:-1.0}"
MAX_ITERATIONS="${MAX_ITERATIONS:-6}"
TOLERANCE="${TOLERANCE:-0.10}"
MIN_MEAN_E="${MIN_MEAN_E:-0.0}"
MAX_MEAN_E="${MAX_MEAN_E:-40.0}"
MIN_MEAN_I="${MIN_MEAN_I:-0.0}"
MAX_MEAN_I="${MAX_MEAN_I:-15.0}"
PROBE_STEP_E="${PROBE_STEP_E:-2.0}"
PROBE_STEP_I="${PROBE_STEP_I:-0.5}"

mkdir -p "${OUT_DIR}/logs/calibration"

"${PYTHON_BIN}" 01_make_silenced_weights.py \
  --results-root "${RESULTS_ROOT}" \
  --seeds "${SEEDS}" \
  2>&1 | tee "${OUT_DIR}/logs/01_verify_weights.log"

EXTRA=()
if [[ "${OVERWRITE:-0}" == "1" ]]; then EXTRA+=(--overwrite); fi

SIM_DIR="${SIM_DIR}" "${PYTHON_BIN}" 02_calibrate_drive_per_seed.py \
  --python "${PYTHON_BIN}" \
  --sim-dir "${SIM_DIR}" \
  --results-root "${RESULTS_ROOT}" \
  --calibration-root "${OUT_DIR}/calibration" \
  --log-dir "${OUT_DIR}/logs/calibration" \
  --seeds "${SEEDS}" \
  --prefix "${PREFIX}" \
  --calibration-replays "${CALIBRATION_REPLAYS}" \
  --drive-log-sigma "${DRIVE_LOG_SIGMA}" \
  --initial-mean-e "${INITIAL_MEAN_E}" \
  --initial-mean-i "${INITIAL_MEAN_I}" \
  --max-iterations "${MAX_ITERATIONS}" \
  --tolerance "${TOLERANCE}" \
  --min-mean-e "${MIN_MEAN_E}" \
  --max-mean-e "${MAX_MEAN_E}" \
  --min-mean-i "${MIN_MEAN_I}" \
  --max-mean-i "${MAX_MEAN_I}" \
  --probe-step-e "${PROBE_STEP_E}" \
  --probe-step-i "${PROBE_STEP_I}" \
  --gpu-ids "${GPU_IDS}" \
  "${EXTRA[@]}" \
  2>&1 | tee "${OUT_DIR}/logs/02_per_seed_calibration.log"

echo "[DONE] ${OUT_DIR}/rate_match_parameters_by_seed.csv"
