#!/usr/bin/env bash
# Train and audit with a private source snapshot even if the worktree changes.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# == 1 && $1 != --contact-height-align ) ]]; then
    echo "Usage: bash scripts/train_r5_v4.sh [--contact-height-align]" >&2
    exit 2
fi
python="$PWD/.venv-a2/bin/python"
parent="$PWD/logs/r5_continue/20261229T022848Z_B9HCBB/train"
test -f "$parent/latest.pt"
test -f "$parent/check-000040/policy.pt"
mkdir -p logs/r5_v4
root=$(mktemp -d "$PWD/logs/r5_v4/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
echo "$root"
git rev-parse HEAD > "$root/revision"
git status --short > "$root/worktree"
git diff HEAD -- a2_stairs > "$root/source.diff"
mkdir -p "$root/source/a2_stairs" "$root/parent/check-000040"
cp scripts/train_r5_v4.sh "$root/launcher.sh"
cp "$parent/latest.pt" "$root/parent/"
cp "$parent/check-000040/policy.pt" "$root/parent/check-000040/"
cp -R a2_stairs/*.py a2_stairs/assets a2_stairs/gait_reference.json "$root/source/a2_stairs/"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
cd "$root/source"
find a2_stairs -type f -print0 | sort -z | xargs -0 sha256sum > "$root/manifest.sha256"
common=(--seed 0 --steps-per-task 250 --eval-every 5 --workers 6 --disk-mb 12288)
run_phase() {
    local phase=$1 code=0
    shift
    local -a cmd=(nice -n 5 "$python" -m a2_stairs.train_r5 --out "$root/$phase"
                  "${common[@]}" "$@")
    printf '%q ' "${cmd[@]}" > "$root/$phase.command"
    date -u +%FT%TZ > "$root/$phase.start"
    "${cmd[@]}" > "$root/$phase.log" 2>&1 || code=$?
    date -u +%FT%TZ > "$root/$phase.end"
    echo "$code" > "$root/$phase.exit"
    sha256sum -c --quiet "$root/manifest.sha256"
    return "$code"
}
# Parse both phases now. A long run can outlive edits to this launcher.
{
    run_phase train --migrate-v4 "$root/parent/latest.pt" --updates 5 --wall-seconds 3600 "$@"
    run_phase audit --resume "$root/train/latest.pt" --audit --updates 1 --wall-seconds 1800
    exit 0
}
