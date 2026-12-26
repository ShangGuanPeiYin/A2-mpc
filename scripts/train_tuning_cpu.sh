#!/usr/bin/env bash
# One fresh, bounded V3 training run. Use tmux for an unattended session.
set -euo pipefail
cd "$(dirname "$0")/.."
id=${1-a2_cpu_$(date -u +%Y%m%dT%H%M%SZ)}
if [[ $# -gt 1 || ! $id =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
    echo "Usage: bash scripts/train_tuning_cpu.sh [RUN_ID]" >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
umask 077
root="$PWD/logs/rl_mpc"
mkdir -p "$root"
exec 9<"$root"
flock -n 9 || { echo "A CPU training run is already active." >&2; exit 1; }
run="$root/$id"
mkdir "$run"
echo "$run"
trap 'rc=$?; printf "finished_utc=%s\nexit_code=%d\n" "$(date -u +%FT%TZ)" "$rc" >> "$run/status"' EXIT
printf 'started_utc=%s\nlauncher_pid=%d\n' "$(date -u +%FT%TZ)" "$$" > "$run/status"
printf 'revision=%s\ncheckpoint=%s\n' "$(git rev-parse HEAD)" "$run/train/latest.pt" >> "$run/status"
git status --short --branch > "$run/worktree.txt"

# Reserve time for the trainer's own shutdown and space for console output.
command_line=(timeout --kill-after=5s 172790s nice -n 10 .venv-a2/bin/python -u
    -m a2_stairs.train_tuning --device cpu --out "$run/train" --seed 0
    --updates 10000 --eval-every 10 --max-steps 200000 --wall-seconds 172750 --disk-mb 8192)
printf '%q ' "${command_line[@]}" > "$run/command.txt"
printf '\n' >> "$run/command.txt"
"${command_line[@]}" 2>&1 | {
    head -c 134217728 > "$run/console.log"
    cat > /dev/null
}
