#!/usr/bin/env bash
# One bounded continuation of the verified R5-B checkpoint, never a fresh start.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --with-audit ) ]]; then
    echo "Usage: bash scripts/train_r5_continue.sh [--with-audit]" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
base=logs/r5_pair/20261228T082804Z_oYCkEk/B/train/latest.pt
test -f "$base"
mkdir -p logs/r5_continue
root=$(mktemp -d "logs/r5_continue/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
echo "$root"
git rev-parse HEAD > "$root/revision"
git status --short > "$root/worktree"
cmd=(nice -n 10 .venv-a2/bin/python -u -m a2_stairs.train_r5
     --migrate-r5b "$base" --loss-mode linear --out "$root/train"
     --seed 0 --workers 6 --steps-per-task 500 --updates 20 --eval-every 5
     --wall-seconds 7200 --disk-mb 16384)
run_phase() {
    local dir=$1 code=0
    shift
    printf '%q ' "$@" > "$dir/command.txt"
    date -u +%FT%TZ > "$dir/start"
    "$@" > "$dir/console.log" 2>&1 || code=$?
    date -u +%FT%TZ > "$dir/end"
    echo "$code" > "$dir/exit_code"
    return "$code"
}
code=0
run_phase "$root" "${cmd[@]}" || code=$?
du -sb "$root/train" > "$root/bytes_used" || true
if [[ $code -ne 0 || ${1:-} != --with-audit ]]; then
    exit "$code"
fi

# The final frozen policy is saved before the course decision. The audit uses
# the post-decision checkpoint, which must contain the very same actor.
final="$root/train/check-000040/policy.pt"
.venv-a2/bin/python - "$root/train" "$final" <<'PYVERIFY'
import json
from pathlib import Path
import sys
import torch
from a2_stairs.r5_ppo import read_checkpoint
from a2_stairs.eval_tuning import digest

folder, final = map(Path, sys.argv[1:])
status = json.loads((folder/'status.json').read_text())
last = read_checkpoint(folder/'latest.pt')
meta = last['metadata']
gate = json.loads(final.with_name('validation.json').read_text())
if (status['reason'] != 'updates' or status['updates'] != 40 or status['pending_eval']
        or meta['updates'] != 40 or meta['pending'] or meta['init'] != 'R5-B'
        or gate['audit'] or gate['update'] != 40 or gate['sha256'] != digest(final)):
    raise SystemExit('expected completed R5-B update 40 with frozen evaluation')
actor = read_checkpoint(final)['actor']
if not all(torch.equal(v, actor[k]) for k, v in last['actor'].items()):
    raise SystemExit('frozen actor does not match latest.pt')
PYVERIFY

mkdir "$root/audit" "$root/compare"
audit=0
run_phase "$root/audit" nice -n 10 .venv-a2/bin/python -u -m a2_stairs.train_r5 \
    --resume "$root/train/latest.pt" --audit --out "$root/audit/run" \
    --workers 6 --seed 0 --steps-per-task 500 --updates 1 --eval-every 5 \
    --wall-seconds 1200 --disk-mb 4096 || audit=$?
compare=0
run_phase "$root/compare" timeout 3600s nice -n 10 .venv-a2/bin/python -u \
    -m scripts.r5_compare --checkpoint "$final" || compare=$?
sed -n 's/^Output: //p' "$root/compare/console.log" > "$root/compare/output_dir"
if [[ $compare -ne 0 ]]; then
    exit "$compare"
fi
.venv-a2/bin/python - "$root/compare/output_dir" <<'PYCHECK'
import json
from pathlib import Path
import sys

out = Path(Path(sys.argv[1]).read_text().strip())
if json.loads((out/'status.json').read_text()).get('complete') is not True:
    raise SystemExit('incomplete independent comparison')
PYCHECK
exit "$audit"
