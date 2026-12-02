#!/usr/bin/env bash
# Regenerate every development result from the cached judgments: replays,
# summaries, trajectories, stop critics, stopping evaluation, reranker table,
# packed episodes and figures. The test split is not touched.
#   bash scripts/20b_dev_run.sh [gpu id for the local stop critic, default 7]
# SKIP_API=1 leaves out the paid GPT critic.
set -euo pipefail
cd "${CARS_ROOT:-/workspace}"
mkdir -p logs
exec > >(tee logs/20b_dev_run.log) 2>&1
GPU=${1:-7}; W=44
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
CRITICS=qwen7b_a,gpt_a; if [ "${SKIP_API:-0}" = 1 ]; then CRITICS=qwen7b_a; fi
HEADLINE=rank_read,rank_skim,cascade,cascade_all,gar,cars
quiet() { grep -v -i -E "warn|opt_res|disp\)" || true; }
echo "development run started $(date -Is)"

echo "== 1. replays, Qwen-7B judge: every policy, four settings (and the recent-issue subset)"
for cfg in "fn lexical" "fn full" "file lexical" "file full"; do set -- $cfg
    python3 scripts/06_replay.py --level $1 --tag qwen7b --features $2 --workers $W 2>&1 | quiet | tail -n 1
    python3 scripts/09_summary.py --stem $1_qwen7b_$2 2>&1 | quiet | grep -E "issues /|CARS - (rank_read|rank_skim|cascade |cascade_all) | - rank_(read|skim)  |CARS at 64k"
    python3 scripts/09_summary.py --stem $1_qwen7b_$2 --recent 2>&1 | quiet | grep -E "issues /"
done

echo "== 2. judge strength: Qwen 1.5B and 3B (function level, and the file level they were judged on), GPT-4.1-mini (function level)"
for tag in qwen1.5b qwen3b; do
    for cfg in "fn lexical" "fn full" "file lexical" "file full"; do set -- $cfg
        python3 scripts/06_replay.py --level $1 --tag $tag --features $2 --workers $W --policies $HEADLINE 2>&1 | quiet | tail -n 1
        python3 scripts/09_summary.py --stem $1_${tag}_$2 2>&1 | quiet | grep -E "issues /"
    done
done
for feats in lexical full; do
    python3 scripts/06_replay.py --level fn --tag gpt41mini --features $feats --workers $W 2>&1 | quiet | tail -n 1
    python3 scripts/09_summary.py --stem fn_gpt41mini_$feats 2>&1 | quiet | grep -E "issues /|CARS - (rank_read|rank_skim|cascade |cascade_all) | - rank_(read|skim)  |CARS at 64k"
    python3 scripts/09_summary.py --stem fn_gpt41mini_$feats --recent 2>&1 | quiet | grep -E "issues /"
done

echo "== 3. cached-prefix cost model, Qwen-7B"
for cfg in "fn lexical" "fn full" "file lexical" "file full"; do set -- $cfg
    python3 scripts/06_replay.py --level $1 --tag qwen7b --features $2 --cost-model cached --workers $W \
        --policies $HEADLINE,cars_read_only 2>&1 | quiet | tail -n 1
    python3 scripts/09_summary.py --stem $1_qwen7b_$2_cached 2>&1 | quiet | grep -E "CARS - (rank_read|rank_skim|cascade |cascade_all) "
done

echo "== 4. published reranker and hybrid"
python3 scripts/13_listwise.py score --split dev 2>&1 | quiet | tail -n 40

echo "== 5. stopping: trajectories, critics, evaluation"
STEMS="fn_qwen7b_lexical fn_qwen7b_full file_qwen7b_lexical file_qwen7b_full"
for stem in $STEMS fn_gpt41mini_lexical fn_gpt41mini_full; do
    IFS=_ read -r level tag feats <<< "$stem"
    python3 scripts/11_trajectories.py --level $level --tag $tag --features $feats --workers 40 2>&1 | quiet | head -n 1
done
T=$(echo $STEMS | sed 's/ /,/g')
CUDA_VISIBLE_DEVICES=$GPU python3 scripts/11b_critic.py --stem $T --critic qwen7b --variant a,b 2>&1 | quiet | grep -v "Loading weights" | tail -n 8
if [ "${SKIP_API:-0}" != 1 ]; then
    python3 scripts/11b_critic.py --stem $T --critic gpt-4.1-mini --variant a --stage critic --stage-cap 4 2>&1 | quiet | tail -n 4
    python3 scripts/11b_critic.py --stem fn_gpt41mini_lexical,fn_gpt41mini_full --critic gpt-4.1-mini --variant a --stage critic --stage-cap 4 2>&1 | quiet | tail -n 2
fi
for stem in $STEMS; do
    for pol in cars cascade rank_read; do
        C=""; if [ $pol = cars ]; then C="--critics $CRITICS"; fi
        OMP_NUM_THREADS=2 python3 scripts/12_stop_eval.py --stem $stem --policy $pol $C 2>&1 | quiet | head -n 3
    done
done
if [ "${SKIP_API:-0}" != 1 ]; then
    for feats in lexical full; do
        OMP_NUM_THREADS=2 python3 scripts/12_stop_eval.py --stem fn_gpt41mini_$feats --policy cars --critics gpt_a 2>&1 | quiet | head -n 3
    done
fi

echo "== 6. packed development episodes and figures"
python3 scripts/14_export_episodes.py 2>&1 | quiet | tail -n 2
python3 scripts/23_example_trace.py --issue django__django-18986 2>&1 | quiet | head -n 1
python3 scripts/21_final_figures.py 2>&1 | quiet | tail -n 1
python3 scripts/22_results_tables.py 2>&1 | quiet | tail -n 1
echo "development run finished $(date -Is)"
