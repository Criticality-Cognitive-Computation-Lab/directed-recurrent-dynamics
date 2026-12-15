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
FORMAL_REPLAYS="${FORMAL_REPLAYS:-10000-10004}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5}"
TASKS_PER_GPU="${TASKS_PER_GPU:-1}"
RATE_MATCH_CSV="${RATE_MATCH_CSV:-${OUT_DIR}/rate_match_parameters_by_seed.csv}"

INTACT_CONDITION="${INTACT_CONDITION:-Trajectory_trained_postoffset_intact_v3}"
SILENCED_CONDITION="${SILENCED_CONDITION:-Trajectory_trained_postoffset_silenced_v3}"
CONDITIONS="${INTACT_CONDITION},${SILENCED_CONDITION}"

mkdir -p "${OUT_DIR}/logs/formal_collection"

if [[ ! -f "${RATE_MATCH_CSV}" ]]; then
  echo "[ERROR] Missing ${RATE_MATCH_CSV}. Run bash run_calibration.sh first." >&2
  exit 2
fi

"${PYTHON_BIN}" 01_make_silenced_weights.py \
  --results-root "${RESULTS_ROOT}" \
  --seeds "${SEEDS}" \
  2>&1 | tee "${OUT_DIR}/logs/01_verify_weights_formal.log"

EXTRA=()
if [[ "${OVERWRITE:-0}" == "1" ]]; then EXTRA+=(--overwrite); fi

SIM_DIR="${SIM_DIR}" "${PYTHON_BIN}" 03_collect_paired_control.py \
  --python "${PYTHON_BIN}" \
  --sim-dir "${SIM_DIR}" \
  --results-root "${RESULTS_ROOT}" \
  --rate-match-csv "${RATE_MATCH_CSV}" \
  --seeds "${SEEDS}" \
  --formal-replays "${FORMAL_REPLAYS}" \
  --calibration-replays "${CALIBRATION_REPLAYS}" \
  --prefix "${PREFIX}" \
  --intact-output-condition "${INTACT_CONDITION}" \
  --silenced-output-condition "${SILENCED_CONDITION}" \
  --gpu-ids "${GPU_IDS}" \
  --tasks-per-gpu "${TASKS_PER_GPU}" \
  --log-dir "${OUT_DIR}/logs/formal_collection" \
  "${EXTRA[@]}" \
  2>&1 | tee "${OUT_DIR}/logs/03_formal_collection.log"

"${PYTHON_BIN}" 04_rate_match_qc.py \
  --results-root "${RESULTS_ROOT}" \
  --outdir "${OUT_DIR}" \
  --seeds "${SEEDS}" \
  --prefix "${PREFIX}" \
  --formal-replays "${FORMAL_REPLAYS}" \
  --conditions "${CONDITIONS}" \
  2>&1 | tee "${OUT_DIR}/logs/04_rate_match_qc.log"

"${PYTHON_BIN}" 05_analyze_silencing_completion.py \
  --results-root "${RESULTS_ROOT}" \
  --outdir "${OUT_DIR}" \
  --seeds "${SEEDS}" \
  --prefix "${PREFIX}" \
  --formal-replays "${FORMAL_REPLAYS}" \
  --conditions "${CONDITIONS}" \
  2>&1 | tee "${OUT_DIR}/logs/05_completion_analysis.log"

"${PYTHON_BIN}" 06_plot_silencing_control.py \
  --analysis-dir "${OUT_DIR}" \
  --conditions "${CONDITIONS}" \
  2>&1 | tee "${OUT_DIR}/logs/06_plot.log"

echo "[DONE] ${OUT_DIR}/figS_recurrent_control.pdf"
