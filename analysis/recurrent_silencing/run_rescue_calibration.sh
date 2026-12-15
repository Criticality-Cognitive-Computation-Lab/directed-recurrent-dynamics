#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

RESULTS_ROOT="${RESULTS_ROOT:-${REPO_ROOT}/results}"
OUT_DIR="${OUT_DIR:-${RESULTS_ROOT}/post_offset_silencing_v3}"
CSV="${OUT_DIR}/UNMATCHED_SEEDS.csv"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ ! -s "${CSV}" ]]; then
  echo "[DONE] No unmatched seeds in ${CSV}"
  exit 0
fi

SEEDS="$(${PYTHON_BIN} - "${CSV}" <<'PY'
import sys, pandas as pd
p = sys.argv[1]
d = pd.read_csv(p)
print(','.join(str(int(x)) for x in d['training_seed'].tolist()))
PY
)"

if [[ -z "${SEEDS}" ]]; then
  echo "[DONE] No unmatched seeds"
  exit 0
fi

echo "[RESCUE] seeds=${SEEDS}"
SEEDS="${SEEDS}" \
CALIBRATION_REPLAYS="${CALIBRATION_REPLAYS:-10020-10027}" \
MAX_ITERATIONS="${MAX_ITERATIONS:-8}" \
MAX_MEAN_E="${MAX_MEAN_E:-50}" \
MAX_MEAN_I="${MAX_MEAN_I:-20}" \
bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_calibration.sh"
