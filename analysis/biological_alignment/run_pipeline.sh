#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${SCRIPT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
SIM_DIR="${SIM_DIR:-${REPO_ROOT}/simulation}"
MAIN_PY="${MAIN_PY:-${SIM_DIR}/main.py}"
RESULTS_ROOT="${RESULTS_ROOT:-${REPO_ROOT}/results}"
MENTALPONG_NPZ="${MENTALPONG_NPZ:-${MENTALPONG_ROOT:?Set MENTALPONG_ROOT or MENTALPONG_NPZ}/prep/mental_pong_canonical_all_hand_occ_reliable.npz}"
OUT_ROOT="${OUT_ROOT:-${RESULTS_ROOT}/biological_alignment}"

TRAINING_SEEDS="${TRAINING_SEEDS:-0-19}"
CONDITIONS="${CONDITIONS:-Raw,Plasticity_only,Trajectory_trained}"
REPLAY_SEEDS="${REPLAY_SEEDS:-10000-10019}"
ROUNDS="${ROUNDS:-20}"
PREFIXES="${PREFIXES:-1,2,3,4}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5}"
TASKS_PER_GPU="${TASKS_PER_GPU:-3}"
N_JOBS="${N_JOBS:-8}"
BIO_N_PERM="${BIO_N_PERM:-2000}"
SNN_N_PERM="${SNN_N_PERM:-200}"
DECODER_N_PERM="${DECODER_N_PERM:-200}"
SKIP_COLLECTION="${SKIP_COLLECTION:-0}"
SKIP_BIOLOGY="${SKIP_BIOLOGY:-0}"

BIO_DIR="${OUT_ROOT}/bio"
SNN_DIR="${OUT_ROOT}/snn"
DECODER_DIR="${OUT_ROOT}/decoder"
FIG_DIR="${OUT_ROOT}/figures"
LOG_DIR="${OUT_ROOT}/logs"
mkdir -p "${BIO_DIR}" "${SNN_DIR}" "${DECODER_DIR}" "${FIG_DIR}" "${LOG_DIR}/collection"

if [[ "${SKIP_COLLECTION}" != "1" ]]; then
  "${PYTHON_BIN}" 00_collect_prefix_data.py \
    --python "${PYTHON_BIN}" --main-py "${MAIN_PY}" --results-root "${RESULTS_ROOT}" \
    --training-seeds "${TRAINING_SEEDS}" --conditions "${CONDITIONS}" \
    --replay-seeds "${REPLAY_SEEDS}" --rounds "${ROUNDS}" --prefixes "${PREFIXES}" \
    --gpu-ids "${GPU_IDS}" --tasks-per-gpu "${TASKS_PER_GPU}" --log-dir "${LOG_DIR}/collection" \
    2>&1 | tee "${LOG_DIR}/00_collect.log"
fi

if [[ "${SKIP_BIOLOGY}" != "1" ]]; then
  "${PYTHON_BIN}" 01_analyze_biology.py \
    --npz "${MENTALPONG_NPZ}" --outdir "${BIO_DIR}" --n-perm "${BIO_N_PERM}" \
    --n-splits 200 --tau-threshold 0.8 --example-mode median \
    2>&1 | tee "${LOG_DIR}/01_biology.log"
fi

"${PYTHON_BIN}" 02_analyze_snn.py   --results-root "${RESULTS_ROOT}"   --outdir "${SNN_DIR}"   --training-seeds "${TRAINING_SEEDS}"   --conditions "${CONDITIONS}"   --replay-seeds "${REPLAY_SEEDS}"   --expected-rounds "${ROUNDS}"   --prefixes "${PREFIXES}"   --n-perm "${SNN_N_PERM}"   --n-splits 200   --n-shuffle 200   --tau-threshold 0.8   --k-step 10   --n-jobs "${N_JOBS}"   --example-group-mode median   --example-replay-mode median   2>&1 | tee "${LOG_DIR}/02_snn.log"

"${PYTHON_BIN}" 03_decode_biology.py   --npz "${MENTALPONG_NPZ}"   --bio-sequence-results "${BIO_DIR}/bio_peak_order_results.npz"   --outdir "${DECODER_DIR}"   --feature-units all   --tie-method ordinal   --n-perm "${DECODER_N_PERM}"   --n-jobs "${N_JOBS}"   2>&1 | tee "${LOG_DIR}/03_decoder.log"

"${PYTHON_BIN}" 04_make_figure.py   --bio-dir "${BIO_DIR}"   --snn-dir "${SNN_DIR}"   --decoder-dir "${DECODER_DIR}"   --outdir "${FIG_DIR}"   2>&1 | tee "${LOG_DIR}/04_figure.log"

"${PYTHON_BIN}" 05_export_manuscript_values.py   --bio-dir "${BIO_DIR}"   --snn-dir "${SNN_DIR}"   --decoder-dir "${DECODER_DIR}"   --output "${OUT_ROOT}/manuscript_values.tex"   2>&1 | tee "${LOG_DIR}/05_export.log"

echo "[DONE] ${OUT_ROOT}"
echo "[MAIN FIGURE] ${FIG_DIR}/figS_biological_alignment.pdf"
echo "[SUMMARY TEXT] ${OUT_ROOT}/manuscript_values_summary.txt"
