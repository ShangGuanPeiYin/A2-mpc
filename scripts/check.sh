#!/usr/bin/env bash
# Run a bounded CPU regression in an already prepared Python environment.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
case "${1:-quick}" in
  quick|cpu) ;;
  *) echo "Usage: bash scripts/check.sh [quick|cpu]" >&2; exit 2 ;;
esac
exec python -B -m pytest -q -p no:cacheprovider a2_stairs/test_planner.py
