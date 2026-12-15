#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${SCRIPT_DIR}"

ROOT="${ROOT:-${REPO_ROOT}/results}"
DYNAMICS_DIR="${DYNAMICS_DIR:-${ROOT}/dynamics}"
SIM_DIR="${SIM_DIR:-${REPO_ROOT}/simulation}"
MAIN_PY="${MAIN_PY:-${SIM_DIR}/main.py}"
FINAL_SEEDS="${FINAL_SEEDS:-0-49}"
CHECKPOINT_SEEDS="${CHECKPOINT_SEEDS:-999,1024}"
CONDITIONS="${CONDITIONS:-Raw,Plasticity_only,Trajectory_trained}"
CHECKPOINT_CONDITIONS="${CHECKPOINT_CONDITIONS:-Plasticity_only,Trajectory_trained}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,3,4,5,6,7}"
export CUDA_VISIBLE_DEVICES
NGPUS="${NGPUS:-$(python - <<'PY'
import os
print(len([x for x in os.environ['CUDA_VISIBLE_DEVICES'].split(',') if x.strip()]))
PY
)}"
TASKS_PER_GPU="${TASKS_PER_GPU:-1}"

mkdir -p "${DYNAMICS_DIR}" "${DYNAMICS_DIR}/logs"

echo "============================================================"
echo "AAAI dynamics / FV manuscript pipeline"
echo "ROOT=${ROOT}"
echo "DYNAMICS_DIR=${DYNAMICS_DIR}"
echo "MAIN_PY=${MAIN_PY}"
echo "GPU IDs=${CUDA_VISIBLE_DEVICES} (logical count=${NGPUS})"
echo "============================================================"

if [[ "${SKIP_CHECKPOINT_SIMULATION:-0}" != "1" ]]; then
  echo "[1/7] Training illustrative checkpoint networks (seeds ${CHECKPOINT_SEEDS})"
  CHECKPOINT_EXTRA=()
  if [[ "${OVERWRITE_CHECKPOINTS:-0}" == "1" ]]; then
    CHECKPOINT_EXTRA+=(--overwrite)
  fi
  python 00_train_checkpoints.py \
    --main-py "${MAIN_PY}" \
    --output-root "${DYNAMICS_DIR}/checkpoint_training" \
    --seeds "${CHECKPOINT_SEEDS}" \
    --conditions "${CHECKPOINT_CONDITIONS}" \
    --rounds 150 \
    --checkpoint-interval 10 \
    --gpu-ids "${CUDA_VISIBLE_DEVICES}" \
    "${CHECKPOINT_EXTRA[@]}" \
    2>&1 | tee "${DYNAMICS_DIR}/logs/01_checkpoint_training.log"

  echo "[2/7] Collecting evoked/spontaneous replays from every checkpoint"
  REPLAY_EXTRA=()
  if [[ "${OVERWRITE_REPLAYS:-0}" == "1" ]]; then
    REPLAY_EXTRA+=(--overwrite)
  fi
  python 01_collect_checkpoint_replays.py \
    --main-py "${MAIN_PY}" \
    --checkpoint-root "${DYNAMICS_DIR}/checkpoint_training" \
    --output-root "${DYNAMICS_DIR}/checkpoint_replays" \
    --seeds "${CHECKPOINT_SEEDS}" \
    --conditions "${CHECKPOINT_CONDITIONS}" \
    --rounds 10-150 \
    --round-step 10 \
    --replay-rounds 10 \
    --gpu-ids "${CUDA_VISIBLE_DEVICES}" \
    --tasks-per-gpu "${TASKS_PER_GPU}" \
    "${REPLAY_EXTRA[@]}" \
    2>&1 | tee "${DYNAMICS_DIR}/logs/02_checkpoint_replays.log"
else
  echo "[1-2/7] SKIP_CHECKPOINT_SIMULATION=1: using existing checkpoint training/replay data"
fi

echo "[3/7] Computing checkpoint FV trajectories"
python 02_compute_checkpoint_fv.py \
  --replay-root "${DYNAMICS_DIR}/checkpoint_replays" \
  --output-dir "${DYNAMICS_DIR}" \
  --seeds "${CHECKPOINT_SEEDS}" \
  --conditions "${CHECKPOINT_CONDITIONS}" \
  --rounds 10-150 \
  --round-step 10 \
  --device cuda \
  --ngpus "${NGPUS}" \
  2>&1 | tee "${DYNAMICS_DIR}/logs/03_checkpoint_fv.log"

echo "[4/7] Loading/recomputing final 50-seed FV metrics"
FINAL_EXTRA=()
if [[ "${FORCE_RECOMPUTE_FINAL_FV:-0}" == "1" ]]; then
  FINAL_EXTRA+=(--force-recompute)
fi
python 03_compute_final_fv.py \
  --results-root "${ROOT}" \
  --output-dir "${DYNAMICS_DIR}" \
  --seeds "${FINAL_SEEDS}" \
  --conditions "${CONDITIONS}" \
  --existing-metrics "${DYNAMICS_DIR}/pca_metrics.csv" \
  --device cuda \
  --ngpus "${NGPUS}" \
  --n-neuron-shuffles 20 \
  "${FINAL_EXTRA[@]}" \
  2>&1 | tee "${DYNAMICS_DIR}/logs/04_final_fv.log"

echo "[5/7] Final paired statistics"
python 04_stats_final_fv.py \
  --metrics "${DYNAMICS_DIR}/final_fv_metrics.csv" \
  --output-dir "${DYNAMICS_DIR}" \
  --conditions "${CONDITIONS}" \
  --bootstrap 20000 \
  2>&1 | tee "${DYNAMICS_DIR}/logs/05_final_stats.log"

echo "[6/7] Exporting every manuscript value"
python 06_export_manuscript_values.py \
  --analysis-dir "${DYNAMICS_DIR}" \
  --stem export_manuscript_values \
  2>&1 | tee "${DYNAMICS_DIR}/logs/06_export_values.log"

echo "[7/7] Creating the five-panel manuscript figure"
python 05_make_main_figure.py \
  --analysis-dir "${DYNAMICS_DIR}" \
  --out-stem fig3_dynamics \
  --dpi 400 \
  2>&1 | tee "${DYNAMICS_DIR}/logs/07_figure.log"

echo "============================================================"
echo "DONE"
echo "Figure: ${DYNAMICS_DIR}/fig3_dynamics.pdf"
echo "PNG:    ${DYNAMICS_DIR}/fig3_dynamics.png"
echo "Values: ${DYNAMICS_DIR}/export_manuscript_values.{csv,json,tex,txt}"
echo "============================================================"
