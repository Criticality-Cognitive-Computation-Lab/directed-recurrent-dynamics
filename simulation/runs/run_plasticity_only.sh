#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${SCRIPT_DIR}"

: "${CUDA_VISIBLE_DEVICES:=0,1,3,4,5,6,7}"
export CUDA_VISIBLE_DEVICES

SEEDS="${SEEDS:-0-49}"
ROOT="${ROOT:-${REPO_ROOT}/results}"
MAIN_PY="${MAIN_PY:-${SCRIPT_DIR}/../main.py}"
EXP_NAME="${EXP_NAME:-Plasticity_only}"
TRAIN_AMP="${TRAIN_AMP:-0}"
RUN_LOG_DIR="${ROOT}/manager_logs"
mkdir -p "${RUN_LOG_DIR}"

EXTRA_ARGS=()
if [ "${OVERWRITE:-0}" = "1" ]; then
    EXTRA_ARGS+=(--overwrite)
fi

echo "[INFO] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[INFO] Seeds=${SEEDS}"
echo "[INFO] Root=${ROOT}"
echo "[INFO] main.py=${MAIN_PY}"
echo "[INFO] Experiment=${EXP_NAME}"
echo "[INFO] Training amp=${TRAIN_AMP}"

python 00_train.py \
    --seeds "${SEEDS}" \
    --root "${ROOT}" \
    --main-py "${MAIN_PY}" \
    --name "${EXP_NAME}" \
    --amp "${TRAIN_AMP}" \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee "${RUN_LOG_DIR}/train_manager_${EXP_NAME}.log"

python 01_collect_replays.py \
    --seeds "${SEEDS}" \
    --root "${ROOT}" \
    --main-py "${MAIN_PY}" \
    --name "${EXP_NAME}" \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee "${RUN_LOG_DIR}/post_train_manager_${EXP_NAME}.log"

echo "[DONE] plasticity-only sample pipeline completed."
