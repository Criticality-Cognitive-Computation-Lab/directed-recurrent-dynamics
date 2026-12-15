#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${SCRIPT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
RESULTS_ROOT="${RESULTS_ROOT:-${CODE_ROOT}/results}"
OUT_DIR="${OUT_DIR:-${RESULTS_ROOT}/symmetrized_control}"
SEEDS="${SEEDS:-0-19}"
REPLAY_SEEDS="${REPLAY_SEEDS:-10000}"
PREFIXES="${PREFIXES:-2}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5}"
WORKERS="${WORKERS:-16}"
TASKS_PER_GPU="${TASKS_PER_GPU:-2}"
OVERWRITE="${OVERWRITE:-0}"
EXTRA=()
if [[ "${OVERWRITE}" == "1" ]]; then EXTRA+=(--overwrite); fi

"${PYTHON_BIN}" 01_make_intervention_weights.py --results-root "${RESULTS_ROOT}" \
  --seeds "${SEEDS}" --workers "${WORKERS}" "${EXTRA[@]}"
"${PYTHON_BIN}" 02_collect_evaluations.py --python "${PYTHON_BIN}" \
  --main-py "${CODE_ROOT}/simulation/main.py" --results-root "${RESULTS_ROOT}" \
  --seeds "${SEEDS}" --replay-seeds "${REPLAY_SEEDS}" --prefixes "${PREFIXES}" \
  --gpu-ids "${GPU_IDS}" --tasks-per-gpu "${TASKS_PER_GPU}" "${EXTRA[@]}"
"${PYTHON_BIN}" 03_analyze_completion.py --python "${PYTHON_BIN}" \
  --results-root "${RESULTS_ROOT}" --outdir "${OUT_DIR}" --seeds "${SEEDS}" \
  --replay-seeds "${REPLAY_SEEDS}" --prefixes "${PREFIXES}"
"${PYTHON_BIN}" 04_plot_completion.py --analysis-dir "${OUT_DIR}"
echo "[DONE] ${OUT_DIR}/figS_symmetrized_control.pdf"
