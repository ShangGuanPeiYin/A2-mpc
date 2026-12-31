#!/usr/bin/env bash
# Continue the evaluated contact-height-aligned policy in a private snapshot.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && ${1-} != --resume-67 ) ]]; then
    echo "Usage: bash scripts/train_r5_v4_long.sh [--resume-67]" >&2
    exit 2
fi
python="$PWD/.venv-a2/bin/python"
test -x "$python"
mkdir -p logs/r5_v4_long
exec 9< logs/r5_v4_long
if ! flock -n 9; then
    echo "Another V4 continuation holds the logs/r5_v4_long lock" >&2
    exit 1
fi

updates=3000
wall_seconds=5184000
disk_mb=98304
if (( $# )); then
    archive="$PWD/logs/r5_v4_long/20261229T072347Z_g33BV2"
    parent="$archive/train"
    companion=collection-000068.pt
    migration=--migrate-timeout-67
    # The interrupted batch used the last complete checkpoint. Never count it
    # as a completed update or restore from the failed sampling state.
    (cd "$archive/source" && sha256sum --quiet -c ../manifest.sha256)
    cmp "$parent/latest.pt" "$parent/$companion"
    updates=$((3045 - 67))
    wall_seconds=$((wall_seconds - 5200))
    used=$(du -s -BM "$archive" | cut -f1)
    disk_mb=$((disk_mb - ${used%M}))
    if (( disk_mb <= 0 )); then
        echo "Previous run exhausted the disk budget." >&2
        exit 1
    fi
else
    parent="$PWD/logs/r5_v4/20261229T034145Z_3GKPC3/train"
    companion=check-000045/policy.pt
    migration=--migrate-v4-long
fi
test -f "$parent/latest.pt"
test -f "$parent/$companion"

root=$(mktemp -d "$PWD/logs/r5_v4_long/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
echo "$root"
git rev-parse HEAD > "$root/revision"
git status --short > "$root/worktree"
git diff HEAD -- a2_stairs > "$root/source.diff"
mkdir -p "$root/source/a2_stairs" "$(dirname "$root/parent/$companion")"
cp scripts/train_r5_v4_long.sh "$root/launcher.sh"
echo "$parent" > "$root/parent.path"
cp "$parent/latest.pt" "$root/parent/"
cp "$parent/$companion" "$root/parent/$companion"
cp -R a2_stairs/*.py a2_stairs/assets a2_stairs/gait_reference.json "$root/source/a2_stairs/"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
cd "$root/source"
find a2_stairs ../parent ../launcher.sh -type f -print0 | sort -z | xargs -0 sha256sum > "$root/manifest.sha256"
cmd=(nice -n 5 "$python" -m a2_stairs.train_r5 --out "$root/train"
     "$migration" "$root/parent/latest.pt" --seed 0 --workers 6 --steps-per-task 500
     --eval-every 5 --updates "$updates" --wall-seconds "$wall_seconds" --disk-mb "$disk_mb")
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
