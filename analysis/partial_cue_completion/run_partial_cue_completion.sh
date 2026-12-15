#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${SCRIPT_DIR}"

ROOT="${ROOT:-${REPO_ROOT}/results}"
MAIN_PY="${MAIN_PY:-${REPO_ROOT}/simulation/main.py}"
PYTHON_BIN="${PYTHON_BIN:-python}"
TRAINING_SEEDS="${TRAINING_SEEDS:-0-49}"
CONDITIONS="${CONDITIONS:-Raw,Plasticity_only,Trajectory_trained}"
PREFIXES="${PREFIXES:-1,2,3,4}"
REPLAY_SEEDS="${REPLAY_SEEDS:-paired}"
REPLAY_ROUNDS="${REPLAY_ROUNDS:-10}"
GPU_IDS="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,3,4,5,6,7}}"
TASKS_PER_GPU="${TASKS_PER_GPU:-3}"
POOL_SIZE="${POOL_SIZE:-5}"
BIN_STEPS="${BIN_STEPS:-20}"
MAP_K="${MAP_K:-150}"
LOCAL_LAG_FRAC="${LOCAL_LAG_FRAC:-0.10}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/partial_cue_completion}"

mkdir -p "${OUTPUT_DIR}"

"${PYTHON_BIN}" 01_collect_partial_cue_replays.py \
  --results-root "${ROOT}" \
  --main-py "${MAIN_PY}" \
  --training-seeds "${TRAINING_SEEDS}" \
  --conditions "${CONDITIONS}" \
  --prefixes "${PREFIXES}" \
  --replay-seeds "${REPLAY_SEEDS}" \
  --rounds "${REPLAY_ROUNDS}" \
  --gpu-ids "${GPU_IDS}" \
  --tasks-per-gpu "${TASKS_PER_GPU}"

"${PYTHON_BIN}" 02_extract_peak_order.py \
  --results-root "${ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --training-seeds "${TRAINING_SEEDS}" \
  --conditions "${CONDITIONS}" \
  --prefixes "${PREFIXES}" \
  --replay-seeds "${REPLAY_SEEDS}" \
  --pool-size "${POOL_SIZE}" \
  --bin-steps "${BIN_STEPS}" \
  --map-k "${MAP_K}" \
  --local-lag-frac "${LOCAL_LAG_FRAC}"

"${PYTHON_BIN}" 03_stats_completion.py \
  --metrics "${OUTPUT_DIR}/peak_order_metrics.csv" \
  --output-dir "${OUTPUT_DIR}"

"${PYTHON_BIN}" 04_plot_partial_cue_completion.py \
  --analysis-dir "${OUTPUT_DIR}"

"${PYTHON_BIN}" 05_export_manuscript_values.py \
  --analysis-dir "${OUTPUT_DIR}"

echo "[DONE] Directional partial-cue analysis saved to ${OUTPUT_DIR}"
echo "[FIGURE] ${OUTPUT_DIR}/fig1_partial_cue_completion.pdf"
echo "[MANUSCRIPT VALUES] ${OUTPUT_DIR}/completion_manuscript_values.tex"
echo "[SUMMARY TEXT] ${OUTPUT_DIR}/completion_manuscript_values_summary.txt"
