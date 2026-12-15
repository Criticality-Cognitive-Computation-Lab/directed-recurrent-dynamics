#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${SCRIPT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
RESULTS_ROOT="${RESULTS_ROOT:-${REPO_ROOT}/results}"
OUT_DIR="${OUT_DIR:-${RESULTS_ROOT}/post_offset_silencing_v3}"
SEEDS="${SEEDS:-0-49}"
PREFIX="${PREFIX:-2}"
FORMAL_REPLAYS="${FORMAL_REPLAYS:-10000-10004}"
INTACT_CONDITION="${INTACT_CONDITION:-Trajectory_trained_postoffset_intact_v3}"
SILENCED_CONDITION="${SILENCED_CONDITION:-Trajectory_trained_postoffset_silenced_v3}"
CONDITIONS="${INTACT_CONDITION},${SILENCED_CONDITION}"
mkdir -p "${OUT_DIR}/logs"

"${PYTHON_BIN}" 04_rate_match_qc.py \
  --results-root "${RESULTS_ROOT}" --outdir "${OUT_DIR}" \
  --seeds "${SEEDS}" --prefix "${PREFIX}" \
  --formal-replays "${FORMAL_REPLAYS}" --conditions "${CONDITIONS}" \
  2>&1 | tee "${OUT_DIR}/logs/04_rate_match_qc.log"

echo "[STEP 05] Analyze only seeds passing formal E/I rate QC"
"${PYTHON_BIN}" 05_analyze_silencing_completion.py \
  --results-root "${RESULTS_ROOT}" --outdir "${OUT_DIR}" \
  --seeds "${SEEDS}" --prefix "${PREFIX}" \
  --formal-replays "${FORMAL_REPLAYS}" --conditions "${CONDITIONS}" \
  2>&1 | tee "${OUT_DIR}/logs/05_completion_analysis.log"

"${PYTHON_BIN}" 06_plot_silencing_control.py \
  --analysis-dir "${OUT_DIR}" --conditions "${CONDITIONS}" \
  2>&1 | tee "${OUT_DIR}/logs/06_plot.log"
