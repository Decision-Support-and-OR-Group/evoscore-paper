#!/usr/bin/env bash
# Single-model comparison on all 72 classes (2026-11-05): full EvoScore configuration
# (5 classical seeds, 12 islands, distribution context, validation floor) with ONE fixed
# model and switching disabled — the "② single model" ablation arm, extended from 8 to 72
# classes and run once per model.  Same pools as the main study (--seed 42).
#
# Each arm is split into NSHARDS shards of disjoint classes that run in parallel into
# <OUT>/<arm>/shard<k>/; scripts/merge_model_comparison.py concatenates them to
# <OUT>/<arm>/results.csv for scripts/analyze_ablation.py-style comparison.
#
# Arms "fs_<model>" (2026-11-06) run the strict FunSearch recipe instead of the full pipeline:
# Best-Fit in every island, no distribution context, fitness arg-max deployed (no validation
# floor), one model, no switching — the October arm6_reference on all 72 classes.
#
# Usage: scripts/run_model_comparison.sh [arm ...]   (default: gemini deepseek)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-results/model_comparison_20261105}
NSHARDS=${NSHARDS:-4}
PY=${PY:-.venv/bin/python}
COMMON="--max-steps 100 --n-episodes 100 --evolution-instances 100 --validation-instances 50 --num-islands 12 --seed 42 --no-rotate"

model_of() { case ${1#fs_} in gemini) echo google/gemini-2.5-flash-lite ;; deepseek) echo deepseek/deepseek-v4-flash ;; qwen) echo qwen/qwen3-coder ;; *) echo "unknown arm $1" >&2; exit 1 ;; esac; }
flags_of() { case $1 in fs_*) echo "--single-seed Best-Fit --no-context --no-validation-floor" ;; *) echo "" ;; esac; }

ALL=$($PY scripts/run_benchmark_funsearch.py --model x --list-categories 2>/dev/null | grep -E '^  [a-z]' | awk '{print $1}')
[ "$(echo "$ALL" | wc -l | tr -d ' ')" -eq 72 ] || { echo "expected 72 classes"; exit 1; }

ARMS=("$@"); [ ${#ARMS[@]} -eq 0 ] && ARMS=(gemini deepseek)
for arm in "${ARMS[@]}"; do
  model=$(model_of $arm); extra=$(flags_of $arm)
  for ((k=0; k<NSHARDS; k++)); do
    cats=$(echo "$ALL" | awk -v k=$k -v n=$NSHARDS 'NR%n==k' | paste -sd, -)
    d=$OUT/$arm/shard$k; mkdir -p "$d"
    echo "[$(date +%H:%M:%S)] start $arm shard$k ($(echo $cats | tr ',' '\n' | wc -l | tr -d ' ') classes)"
    $PY scripts/run_benchmark_funsearch.py --models "$model" $COMMON $extra --categories "$cats" \
      --output-dir "$d" --discovered-name "EvoScore[$arm]" > "$d/run.log" 2>&1 &
  done
done
wait
echo "[$(date +%H:%M:%S)] all shards finished"
