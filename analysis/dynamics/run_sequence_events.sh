#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

ROOT="${ROOT:-${REPO_ROOT}/results}"
SEEDS="${SEEDS:-0-49}"
EXP_NAMES="${EXP_NAMES:-Raw,Plasticity_only,Trajectory_trained}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/sequence_events}"
WORKERS="${WORKERS:-8}"
N_EXAMPLES="${N_EXAMPLES:-3}"

python 04_sequence_event_analysis.py \
  --results-root "${ROOT}" \
  --seeds "${SEEDS}" \
  --exp-names "${EXP_NAMES}" \
  --workers "${WORKERS}" \
  --output-dir "${OUTPUT_DIR}"

python 05_stats_sequence_events.py \
  --results-root "${ROOT}" \
  --exp-names "${EXP_NAMES}" \
  --output-dir "${OUTPUT_DIR}"

python 06_visualize_sequence_events.py \
  --results-root "${ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --exp-names "${EXP_NAMES}" \
  --condition "Trajectory_trained" \
  --n-examples "${N_EXAMPLES}"

# ROOT=${RESULTS_ROOT} SEEDS=0-34 WORKERS=8 N_EXAMPLES=3 bash run_sequence_events.sh
