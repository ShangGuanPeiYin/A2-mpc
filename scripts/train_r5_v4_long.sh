#!/usr/bin/env bash
# Continue the evaluated contact-height-aligned policy in a private snapshot.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# )); then
    echo "Usage: bash scripts/train_r5_v4_long.sh" >&2
    exit 2
fi
python="$PWD/.venv-a2/bin/python"
parent="$PWD/logs/r5_v4/20261229T034145Z_3GKPC3/train"
test -x "$python"
test -f "$parent/latest.pt"
test -f "$parent/check-000045/policy.pt"
mkdir -p logs/r5_v4_long
exec 9< logs/r5_v4_long
if ! flock -n 9; then
    echo "Another V4 continuation holds the logs/r5_v4_long lock" >&2
    exit 1
fi

root=$(mktemp -d "$PWD/logs/r5_v4_long/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
echo "$root"
git rev-parse HEAD > "$root/revision"
git status --short > "$root/worktree"
git diff HEAD -- a2_stairs > "$root/source.diff"
mkdir -p "$root/source/a2_stairs" "$root/parent/check-000045"
cp scripts/train_r5_v4_long.sh "$root/launcher.sh"
echo "$parent" > "$root/parent.path"
cp "$parent/latest.pt" "$root/parent/"
cp "$parent/check-000045/policy.pt" "$root/parent/check-000045/"
cp -R a2_stairs/*.py a2_stairs/assets a2_stairs/gait_reference.json "$root/source/a2_stairs/"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
cd "$root/source"
find a2_stairs ../parent ../launcher.sh -type f -print0 | sort -z | xargs -0 sha256sum > "$root/manifest.sha256"
cmd=(nice -n 5 "$python" -m a2_stairs.train_r5 --out "$root/train"
     --migrate-v4-long "$root/parent/latest.pt" --seed 0 --workers 6 --steps-per-task 500
     --eval-every 5 --updates 3000 --wall-seconds 5184000 --disk-mb 98304)
# Parse the entire block now so later launcher edits cannot affect this run.
{
    printf '%q ' "${cmd[@]}" > "$root/train.command"
    date -u +%FT%TZ > "$root/train.start"
    code=0
    "${cmd[@]}" > "$root/train.log" 2>&1 || code=$?
    date -u +%FT%TZ > "$root/train.end"
    sha256sum --quiet -c "$root/manifest.sha256" >> "$root/train.log" 2>&1 || code=1
    echo "$code" > "$root/train.exit"
    exit "$code"
}
