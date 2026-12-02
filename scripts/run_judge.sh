#!/usr/bin/env bash
# Run the judge over the development pool, one shard per GPU.
#   bash scripts/run_judge.sh <model> <variant> "<gpu ids>" [extra 05_judge.py args]
set -euo pipefail
MODEL=$1; VARIANT=$2; GPUS=($3); shift 3
N=${#GPUS[@]}
TAG=$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')
mkdir -p logs
for i in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} python3 scripts/05_judge.py --model "$MODEL" --variant "$VARIANT" \
        --shard "$i" --nshards "$N" "$@" > "logs/05_${TAG}_${VARIANT}_${i}.log" 2>&1 &
done
wait
grep -h "tok/s" logs/05_${TAG}_${VARIANT}_*.log | tail -n "$N"
