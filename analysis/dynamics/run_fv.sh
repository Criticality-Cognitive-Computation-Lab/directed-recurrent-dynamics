#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

ROOT="${ROOT:-${REPO_ROOT}/results}"
SEEDS="${SEEDS:-0-49}"
EXP_NAMES="${EXP_NAMES:-Raw,Plasticity_only,Trajectory_trained}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/dynamics}"
DEVICE="${DEVICE:-cuda}"
NGPUS="${NGPUS:-7}"
N_SHUFFLES="${N_SHUFFLES:-20}"

python 01_compute_fv.py \
  --results-root "${ROOT}" \
  --seeds "${SEEDS}" \
  --exp-names "${EXP_NAMES}" \
  --device "${DEVICE}" \
  --ngpus "${NGPUS}" \
  --n-neuron-shuffles "${N_SHUFFLES}" \
  --output-dir "${OUTPUT_DIR}"

python 02_stats_fv.py \
  --results-root "${ROOT}" \
  --exp-names "${EXP_NAMES}" \
  --output-dir "${OUTPUT_DIR}"

python 03_visualize_fv.py \
  --results-root "${ROOT}" \
  --exp-names "${EXP_NAMES}" \
  --output-dir "${OUTPUT_DIR}"

# CUDA_VISIBLE_DEVICES=0,1,3,4,5,6,7 ROOT=${RESULTS_ROOT} SEEDS=0-49 NGPUS=7 N_SHUFFLES=100 bash run_fv.sh