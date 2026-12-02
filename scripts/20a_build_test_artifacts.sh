#!/usr/bin/env bash
# Build everything for the sealed test split that does not need its labels:
# index, dense scores, views, judgments, reranker runs. Allowed after the
# stage-1 freeze (STAGE1.md). Nothing here scores anything.
#   bash scripts/20a_build_test_artifacts.sh cpu          # index, chunks, embed + score on GPU $EMBED_GPU, views
#   bash scripts/20a_build_test_artifacts.sh judges "0 1 2 3 4 5 6"
#   bash scripts/20a_build_test_artifacts.sh gpt
#   bash scripts/20a_build_test_artifacts.sh listwise "0 1 2 3 4 5 6"
set -euo pipefail
cd /workspace
test -f STAGE1.md || { echo "STAGE1.md missing: stage-1 freeze first"; exit 1; }
export JAX_PLATFORMS=cpu
STAGE=$1; GPUS=(${2:-0}); N=${#GPUS[@]}
mkdir -p logs

run_shards() {   # run_shards <log prefix> <command...>: one process per GPU, shard i of N
    local prefix=$1; shift
    for i in "${!GPUS[@]}"; do
        CUDA_VISIBLE_DEVICES=${GPUS[$i]} "$@" --shard "$i" --nshards "$N" > "logs/${prefix}_${i}.log" 2>&1 &
    done
    wait
}

case $STAGE in
cpu)
    G=${EMBED_GPU:-7}
    CUDA_VISIBLE_DEVICES= python3 scripts/02_build_index.py --split test --workers 44 > logs/t02_index.log 2>&1
    CUDA_VISIBLE_DEVICES= python3 scripts/03_dense.py chunks --split test --workers 44 > logs/t03_chunks.log 2>&1
    CUDA_VISIBLE_DEVICES=$G python3 scripts/03_dense.py embed --split test --shard 0 --nshards 1 > logs/t03_embed.log 2>&1
    CUDA_VISIBLE_DEVICES=$G python3 scripts/03_dense.py score --split test > logs/t03_score.log 2>&1
    CUDA_VISIBLE_DEVICES= python3 scripts/04_views.py --split test --workers 32 > logs/t04_views.log 2>&1
    CUDA_VISIBLE_DEVICES= python3 scripts/04b_fn_views.py --split test --workers 44 > logs/t04b_fn.log 2>&1
    tail -n 2 logs/t02_index.log logs/t03_chunks.log logs/t03_embed.log logs/t03_score.log logs/t04b_fn.log | cut -c1-160
    echo "views: $(ls data/views | wc -l) files; fn pools: $(ls data/fn | wc -l) files"
    ;;
judges)
    Q=Qwen/Qwen2.5-Coder
    run_shards t05_qwen7b_file python3 scripts/05_judge.py --model $Q-7B-Instruct --variant yesno --subset test
    run_shards t05_qwen7b_fn   python3 scripts/05_judge.py --model $Q-7B-Instruct --variant fn --level fn --subset test
    for size in 3B 1.5B; do      # smaller judges: outlines and function bodies only (judge-strength analysis)
        run_shards t05_qwen${size}_skim python3 scripts/05_judge.py --model $Q-$size-Instruct --variant yesno --views skim --subset test
        run_shards t05_qwen${size}_fn   python3 scripts/05_judge.py --model $Q-$size-Instruct --variant fn --level fn --subset test
    done
    for t in qwen7b qwen3b qwen1.5b; do echo "$t: file $(ls data/judge/$t/yesno | wc -l), fn $(ls data/judge_fn/$t | wc -l)"; done
    ;;
gpt)
    CUDA_VISIBLE_DEVICES= python3 scripts/05b_judge_api.py forecast --model gpt-4.1-mini --subset test --kinds skim,fn
    CUDA_VISIBLE_DEVICES= python3 scripts/05b_judge_api.py run --model gpt-4.1-mini --subset test --kinds skim,fn --stage test \
        --stage-cap 15 --rpm 15000 --tpm 30000000 --concurrency 160 > logs/t05b_gpt41mini.log 2>&1
    tail -n 2 logs/t05b_gpt41mini.log | cut -c1-170
    CUDA_VISIBLE_DEVICES= python3 scripts/05b_judge_api.py assemble --model gpt-4.1-mini --subset test --kinds skim,fn
    ;;
listwise)
    SOURCES=${3:-dense}; TOPS=${4:-100,10,20,50}
    if [ "$SOURCES" = dense ]; then CUDA_VISIBLE_DEVICES= python3 scripts/13_listwise.py cand --split test --workers 40 > logs/t13_cand.log 2>&1; fi
    run_shards "t13_listwise_${SOURCES//,/+}" python3 scripts/13_listwise.py rerank --split test --source "$SOURCES" --top "$TOPS"
    grep -h "done in" logs/t13_listwise_${SOURCES//,/+}_*.log | tail -n "$N"
    ;;
sources)   # our prior and CARS rankings on the test split (needs the Qwen-7B test judgments; reads no labels)
    CUDA_VISIBLE_DEVICES= python3 scripts/13_listwise.py sources --split test --workers 40 2>&1 | grep -v -i warn | tail -3
    ;;
*) echo "unknown stage $STAGE"; exit 1 ;;
esac
