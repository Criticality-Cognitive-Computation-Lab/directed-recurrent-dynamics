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
EXP_NAME="${EXP_NAME:-Raw}"
REPLAY_ROUNDS="${REPLAY_ROUNDS:-10}"
STABLE_SINCE="${STABLE_SINCE:-1500}"
INPUT_CYCLE="${INPUT_CYCLE:-1320}"
NONE_STEPS="${NONE_STEPS:-$((STABLE_SINCE + INPUT_CYCLE * REPLAY_ROUNDS))}"
MAX_PARALLEL="${MAX_PARALLEL:-}"
SLEEP_AFTER_TASK="${SLEEP_AFTER_TASK:-3}"
RUN_LOG_DIR="${ROOT}/manager_logs"
mkdir -p "${RUN_LOG_DIR}"

# Keep allocator behavior conservative for tight-memory runs.
: "${PYTORCH_NO_CUDA_MEMORY_CACHING:=1}"
: "${MALLOC_TRIM_THRESHOLD_:=0}"
export PYTORCH_NO_CUDA_MEMORY_CACHING
export MALLOC_TRIM_THRESHOLD_

parse_seeds() {
    python - "$1" <<'PY'
import sys

raw = sys.argv[1]
seeds = []
for part in raw.split(","):
    part = part.strip()
    if not part:
        continue
    if "-" in part:
        start, end = [int(x.strip()) for x in part.split("-", 1)]
        step = 1 if end >= start else -1
        seeds.extend(range(start, end + step, step))
    else:
        seeds.append(int(part))
print(" ".join(str(x) for x in dict.fromkeys(seeds)))
PY
}

IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
GPU_COUNT=0
for gpu in "${GPU_IDS[@]}"; do
    gpu="${gpu//[[:space:]]/}"
    if [ -n "${gpu}" ]; then
        GPU_IDS[GPU_COUNT]="${gpu}"
        GPU_COUNT=$((GPU_COUNT + 1))
    fi
done
if [ "${GPU_COUNT}" -eq 0 ]; then
    echo "[ERROR] CUDA_VISIBLE_DEVICES is empty." >&2
    exit 1
fi
if [ -z "${MAX_PARALLEL}" ]; then
    MAX_PARALLEL="${GPU_COUNT}"
fi
if [ "${MAX_PARALLEL}" -lt 1 ]; then
    echo "[ERROR] MAX_PARALLEL must be >= 1." >&2
    exit 1
fi
if [ "${MAX_PARALLEL}" -gt "${GPU_COUNT}" ]; then
    echo "[WARN] MAX_PARALLEL=${MAX_PARALLEL} exceeds GPU count ${GPU_COUNT}; using ${GPU_COUNT}."
    MAX_PARALLEL="${GPU_COUNT}"
fi

echo "[INFO] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[INFO] Seeds=${SEEDS}"
echo "[INFO] Root=${ROOT}"
echo "[INFO] main.py=${MAIN_PY}"
echo "[INFO] Experiment=${EXP_NAME}"
echo "[INFO] Replay rounds=${REPLAY_ROUNDS}"
echo "[INFO] None steps=${NONE_STEPS}"
echo "[INFO] Max parallel tasks=${MAX_PARALLEL}"
echo "[INFO] Sleep after task=${SLEEP_AFTER_TASK}s"

run_one() {
    local seed="$1"
    local variant="$2"
    local gpu="$3"
    local seed_root="${ROOT}/Seed${seed}"
    local log_dir="${seed_root}/logs"
    local exp_dir="${seed_root}/${EXP_NAME}"
    local summary="${exp_dir}/summary_${variant}.pt"
    mkdir -p "${log_dir}"

    if [ -f "${summary}" ] && [ "${OVERWRITE:-0}" != "1" ]; then
        echo "[SKIP] Seed ${seed} ${variant}: ${summary} exists."
        return 0
    fi

    local cmd=(
        python "${MAIN_PY}"
        --root "${seed_root}"
        --seed "${seed}"
        --name "${EXP_NAME}"
        --use_stdp False
        --input "${variant}"
        --rounds "${REPLAY_ROUNDS}"
        --save_weights False
        --save_final_weights False
        --save_v_traces False
        --save_firing_rate -1
        --suffix "_${variant}"
    )
    if [ "${variant}" = "none" ]; then
        cmd+=(--steps "${NONE_STEPS}")
    fi

    echo "[RUN] Seed ${seed} ${variant} on GPU ${gpu}"
    CUDA_VISIBLE_DEVICES="${gpu}" "${cmd[@]}" > "${log_dir}/raw_${variant}.out" 2>&1
}

active=0
task_idx=0
for seed in $(parse_seeds "${SEEDS}"); do
    for variant in tracks none; do
        gpu="${GPU_IDS[$((task_idx % GPU_COUNT))]}"
        run_one "${seed}" "${variant}" "${gpu}" &
        active=$((active + 1))
        task_idx=$((task_idx + 1))
        if [ "${active}" -ge "${MAX_PARALLEL}" ]; then
            wait -n
            active=$((active - 1))
            sleep "${SLEEP_AFTER_TASK}"
        fi
    done
done
wait

echo "[DONE] Raw post-train replay pipeline completed."
