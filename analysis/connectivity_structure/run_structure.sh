#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${SCRIPT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
ROOT="${ROOT:-${REPO_ROOT}/results}"
SEEDS="${SEEDS:-0-49}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/structure_analysis}"
CONDITIONS="${CONDITIONS:-Plasticity_only,Trajectory_trained}"
TRAINED_CONDITION="${TRAINED_CONDITION:-Trajectory_trained}"
CONTROL_CONDITION="${CONTROL_CONDITION:-Plasticity_only}"

PHASE_DURATION="${PHASE_DURATION:-20}"
RADIUS="${RADIUS:-6}"
AMPLITUDE="${AMPLITUDE:-20}"
BOUNDS="${BOUNDS:-0.1,0.9}"
SPEED="${SPEED:-0.15}"
CONTROLS_PER_TRANSITION="${CONTROLS_PER_TRANSITION:-4}"
CONTROL_SELECTION_SEED="${CONTROL_SELECTION_SEED:-20260715}"

EXTRA_COMPUTE_ARGS=()
if [[ "${REBUILD_PLAN:-0}" == "1" ]]; then
  EXTRA_COMPUTE_ARGS+=(--rebuild-plan)
fi
if [[ "${OVERWRITE:-0}" == "1" ]]; then
  EXTRA_COMPUTE_ARGS+=(--overwrite)
fi

mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/logs"

echo "[INFO] ROOT=${ROOT}"
echo "[INFO] SEEDS=${SEEDS}"
echo "[INFO] OUTPUT_DIR=${OUTPUT_DIR}"

"${PYTHON_BIN}" 01_compute_structure.py \
  --results-root "${ROOT}" \
  --seeds "${SEEDS}" \
  --conditions "${CONDITIONS}" \
  --trained-condition "${TRAINED_CONDITION}" \
  --control-condition "${CONTROL_CONDITION}" \
  --output-dir "${OUTPUT_DIR}" \
  --phase-duration "${PHASE_DURATION}" \
  --radius "${RADIUS}" \
  --amplitude "${AMPLITUDE}" \
  --bounds "${BOUNDS}" \
  --speed "${SPEED}" \
  --controls-per-transition "${CONTROLS_PER_TRANSITION}" \
  --control-selection-seed "${CONTROL_SELECTION_SEED}" \
  "${EXTRA_COMPUTE_ARGS[@]}" \
  2>&1 | tee "${OUTPUT_DIR}/logs/compute_structure.log"

"${PYTHON_BIN}" 02_stats_structure.py \
  --results-root "${ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --trained-condition "${TRAINED_CONDITION}" \
  --control-condition "${CONTROL_CONDITION}" \
  2>&1 | tee "${OUTPUT_DIR}/logs/stats_structure.log"

"${PYTHON_BIN}" 03_visualize_structure.py \
  --results-root "${ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --trained-condition "${TRAINED_CONDITION}" \
  --control-condition "${CONTROL_CONDITION}" \
  2>&1 | tee "${OUTPUT_DIR}/logs/plot_structure.log"

"${PYTHON_BIN}" 04_export_manuscript_values.py \
  --output-dir "${OUTPUT_DIR}" \
  --trained-condition "${TRAINED_CONDITION}" \
  --control-condition "${CONTROL_CONDITION}" \
  2>&1 | tee "${OUTPUT_DIR}/logs/export_manuscript_values.log"

echo "[DONE] Structural connectivity analysis completed."
echo "[FIGURE] ${OUTPUT_DIR}/fig2_directed_connectivity.pdf"
echo "[VALUES] ${OUTPUT_DIR}/structure_manuscript_values.tex"
echo "[SUMMARY] ${OUTPUT_DIR}/structure_manuscript_values_summary.txt"
