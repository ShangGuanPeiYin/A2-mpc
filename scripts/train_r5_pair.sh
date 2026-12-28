#!/usr/bin/env bash
# Start from the repository root inside a dedicated terminal or tmux session.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
base=logs/rl_mpc/a2_r4_5d_cpu_20261227T142746Z/train/check-000040/passed.pt
test -f "$base"
mkdir -p logs/r5_pair
root=$(mktemp -d "logs/r5_pair/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
echo "$root"
git rev-parse HEAD > "$root/revision"
git status --short > "$root/worktree"
run_arm() {
    local arm=$1
    shift
    local folder="$root/$arm"
    mkdir "$folder"
    local -a cmd=(nice -n 10 .venv-a2/bin/python -u -m a2_stairs.train_r5
        --out "$folder/train" --seed 0 --workers 3 --steps-per-task 220
        --updates 20 --eval-every 5 --wall-seconds 7200 --disk-mb 8192 "$@")
    printf '%q ' "${cmd[@]}" > "$folder/command.txt"
    date -u +%FT%TZ > "$folder/start"
    local code=0
    "${cmd[@]}" > "$folder/console.log" 2>&1 || code=$?
    date -u +%FT%TZ > "$folder/end"
    echo "$code" > "$folder/exit_code"
    return "$code"
}
run_arm A &
a=$!
run_arm B --init-r4 "$base" &
b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
exit "$status"
