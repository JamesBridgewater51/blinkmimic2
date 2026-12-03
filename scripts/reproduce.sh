#!/bin/bash
# Train and evaluate three X2 Ultra seeds on the selected motion library.
# Train on an otherwise idle GPU: the minutes depend on it.
# Usage: bash scripts/reproduce.sh logs/reproduce
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=${STORAGE_ROOT:-/data/liuminghao}
OUT=${1:-$ROOT/logs/blinkmimic2/x2-ultra/reproduce}
for s in 1 2 3; do
  bash scripts/train.sh "$OUT/s$s" --seed "$s"
  bash scripts/eval_full.sh "$OUT/s$s/policy"
done
for s in 1 2 3; do
  echo "seed $s: $(cut -d: -f2 "$OUT/s$s/time.txt") | $(uv run python tools/merge_eval.py "$OUT/s$s/policy")"
done
