#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${SCRIPT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
SIM_DIR="${SIM_DIR:-${REPO_ROOT}/simulation}"
MAIN_PY="${MAIN_PY:-${SIM_DIR}/main.py}"
RESULTS_ROOT="${RESULTS_ROOT:-${REPO_ROOT}/results}"
OUT_DIR="${OUT_DIR:-${RESULTS_ROOT}/shuffle_control}"
SEEDS="${SEEDS:-0-49}"
REPLAY_SEEDS="${REPLAY_SEEDS:-10000-10000}"
PREFIXES="${PREFIXES:-2}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5}"
TASKS_PER_GPU="${TASKS_PER_GPU:-1}"
OVERWRITE="${OVERWRITE:-0}"
mkdir -p "${OUT_DIR}/logs"

EXTRA=()
if [[ "${OVERWRITE}" == "1" ]]; then EXTRA+=(--overwrite); fi

"${PYTHON_BIN}" 01_make_shuffled_weights.py \
  --results-root "${RESULTS_ROOT}" \
  --seeds "${SEEDS}" \
  "${EXTRA[@]}" \
  2>&1 | tee "${OUT_DIR}/logs/01_weights.log"

"${PYTHON_BIN}" 02_collect_shuffle_evaluations.py \
  --python "${PYTHON_BIN}" \
  --main-py "${MAIN_PY}" \
  --results-root "${RESULTS_ROOT}" \
  --seeds "${SEEDS}" \
  --replay-seeds "${REPLAY_SEEDS}" \
  --prefixes "${PREFIXES}" \
  --prefix-rounds 20 \
  --evoked-rounds 10 \
  --spontaneous-rounds 10 \
  --gpu-ids "${GPU_IDS}" \
  --tasks-per-gpu "${TASKS_PER_GPU}" \
  --log-dir "${OUT_DIR}/logs/collection" \
  "${EXTRA[@]}" \
  2>&1 | tee "${OUT_DIR}/logs/02_collection.log"

"${PYTHON_BIN}" 03_analyze_completion.py \
  --results-root "${RESULTS_ROOT}" \
  --outdir "${OUT_DIR}" \
  --seeds "${SEEDS}" \
  --replay-seeds "${REPLAY_SEEDS}" \
  --prefixes "${PREFIXES}" \
  2>&1 | tee "${OUT_DIR}/logs/03_completion.log"

# FV uses a GPU and is safest with one analysis process. Set DEVICE=cpu for CPU-only execution.
"${PYTHON_BIN}" 04_analyze_spontaneous.py \
  --results-root "${RESULTS_ROOT}" \
  --outdir "${OUT_DIR}" \
  --seeds "${SEEDS}" \
  --device "${DEVICE:-cuda:0}" \
  --workers 1 \
  2>&1 | tee "${OUT_DIR}/logs/04_spontaneous.log"

"${PYTHON_BIN}" 05_plot_shuffle_control.py \
  --results-root "${RESULTS_ROOT}" \
  --analysis-dir "${OUT_DIR}" \
  2>&1 | tee "${OUT_DIR}/logs/05_figure.log"

echo "[DONE] ${OUT_DIR}/figS_shuffle_control.pdf"
