#!/bin/bash
# Evaluate every X2 Ultra motion: four shards in parallel, then merged.
# Usage: bash scripts/eval_full.sh logs/run_s1/policy
set -euo pipefail
cd "$(dirname "$0")/.."
A=${1:?policy dir}
ROOT=${STORAGE_ROOT:-/data/liuminghao}
MOTIONS=${MOTIONS:-$ROOT/datasets/bones-seed/converted/agibot-x2ultra/npz-50hz}
BONES_LIB=${BONES_LIB:-$MOTIONS}
mkdir -p "$A/shards"
if [[ -z ${LIST:-} ]]; then
  LIST="$A/motion_names.txt"
  find "$MOTIONS" -maxdepth 1 -type f -name '*.npz' -printf '%f\n' | sed 's/\.npz$//' | sort > "$LIST"
fi
split -n l/4 -d -a 1 "$LIST" "$A/shards/part_"
for k in 0 1 2 3; do
  uv run python -u tools/evaluate.py --run_dir "$A" --bones_lib "$BONES_LIB" --bones_list "$A/shards/part_$k" --tag "full$k" > "$A/eval_full$k.log" 2>&1 &
  sleep 2
done
wait
uv run python tools/merge_eval.py "$A"
