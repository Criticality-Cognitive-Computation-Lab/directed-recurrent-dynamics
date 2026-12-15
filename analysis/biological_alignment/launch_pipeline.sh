#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-${REPO_ROOT}/results}"
OUT_ROOT="${OUT_ROOT:-${RESULTS_ROOT}/biological_alignment}"
export RESULTS_ROOT OUT_ROOT
mkdir -p "${OUT_ROOT}/logs"
nohup bash "${SCRIPT_DIR}/run_pipeline.sh" > "${OUT_ROOT}/logs/pipeline.out" 2>&1 &
echo "Launched biological-alignment pipeline. PID=$!"
echo "Log: ${OUT_ROOT}/logs/pipeline.out"
