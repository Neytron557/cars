#!/usr/bin/env bash
# The one command that scores the sealed test split. It refuses to run before
# the stage-2 freeze (FREEZE.md) and keeps its console output in
# logs/20_test_run.log. Everything it runs is listed in docs/test_plan.md.
#   bash scripts/20_test_run.sh [gpu id for the local stop critic, default 7]
# SKIP_API=1 leaves out the paid GPT critic (used only when rehearsing this script on development data).
set -euo pipefail
cd "${CARS_ROOT:-/workspace}"
test -f FREEZE.md || { echo "FREEZE.md missing: stage-2 freeze first"; exit 1; }
mkdir -p logs
exec > >(tee logs/20_test_run.log) 2>&1
GPU=${1:-7}; W=44
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
CRITICS=qwen7b_a,gpt_a; if [ "${SKIP_API:-0}" = 1 ]; then CRITICS=qwen7b_a; fi
CRITIC_STAGE=${CRITIC_STAGE:-critic_test}      # ledger stage of the paid critic (a rehearsal uses its own)
echo "test run started $(date -Is) at commit $(git rev-parse HEAD 2>/dev/null || echo n/a)"
python3 scripts/20c_preflight.py | grep -v "^ok" || true
python3 scripts/20c_preflight.py > /dev/null || { echo "test inputs incomplete: nothing scored"; exit 1; }
(git status --porcelain -- cars scripts tests 2>/dev/null || true) | sed 's/^/  uncommitted: /'
HEADLINE=rank_read,rank_skim,cascade,cascade_all,gar,cars
quiet() { grep -v -i -E "warn|opt_res|disp\)" || true; }

echo "== 1. replays, Qwen-7B judge (confirmatory): every policy, four settings"
for cfg in "fn lexical" "fn full" "file lexical" "file full"; do set -- $cfg
    python3 scripts/06_replay.py --level $1 --tag qwen7b --features $2 --eval-split test --workers $W 2>&1 | quiet | tail -n 1
    python3 scripts/09_summary.py --stem $1_qwen7b_$2_test --rankers-from $1_qwen7b_$2 2>&1 | quiet | grep -E "issues /|CARS - (rank_read|rank_skim|cascade |cascade_all) | - rank_(read|skim)  |CARS at 64k"
    python3 scripts/09_summary.py --stem $1_qwen7b_$2_test --rankers-from $1_qwen7b_$2 --recent 2>&1 | quiet | grep -E "issues /|CARS - (rank_read|rank_skim|cascade |cascade_all) | - rank_(read|skim)  |CARS at 64k"
done

echo "== 2. judge strength, function level: Qwen 1.5B, Qwen 3B, GPT-4.1-mini"
for feats in lexical full; do
    for tag in qwen1.5b qwen3b; do
        python3 scripts/06_replay.py --level fn --tag $tag --features $feats --eval-split test --workers $W --policies $HEADLINE 2>&1 | quiet | tail -n 1
        python3 scripts/09_summary.py --stem fn_${tag}_${feats}_test --rankers-from fn_${tag}_${feats} 2>&1 | quiet | grep -E "issues /|^prior|^final|CARS at 64k"
    done
    if [ "$(ls data/judge_fn/gpt41mini 2>/dev/null | wc -l)" -ge 559 ]; then
        python3 scripts/06_replay.py --level fn --tag gpt41mini --features $feats --eval-split test --workers $W 2>&1 | quiet | tail -n 1
        python3 scripts/09_summary.py --stem fn_gpt41mini_${feats}_test --rankers-from fn_gpt41mini_${feats} 2>&1 | quiet | grep -E "issues /|^prior|^final|CARS - (rank_read|rank_skim|cascade |cascade_all) | - rank_(read|skim)  |CARS at 64k"
    else
        echo "GPT judgments for the test split are missing: skipped"
    fi
done

echo "== 3. cached-prefix cost model, Qwen-7B"
for cfg in "fn lexical" "fn full" "file lexical" "file full"; do set -- $cfg
    python3 scripts/06_replay.py --level $1 --tag qwen7b --features $2 --eval-split test --cost-model cached --workers $W \
        --policies $HEADLINE,cars_read_only 2>&1 | quiet | tail -n 1
    python3 scripts/09_summary.py --stem $1_qwen7b_$2_cached_test --rankers-from $1_qwen7b_$2_cached 2>&1 | quiet | grep -E "CARS - (rank_read|rank_skim|cascade |cascade_all) "
done

echo "== 4. published reranker and hybrid"
python3 scripts/13_listwise.py score --split test 2>&1 | quiet | tail -n 40

echo "== 5. stopping: trajectories, critics, evaluation"
STEMS="fn_qwen7b_lexical fn_qwen7b_full file_qwen7b_lexical file_qwen7b_full"
for stem in $STEMS; do
    IFS=_ read -r level tag feats <<< "$stem"
    python3 scripts/11_trajectories.py --level $level --tag $tag --features $feats --eval-split test --workers 40 2>&1 | quiet | head -n 1
done
T=$(echo $STEMS | sed 's/ /_test,/g')_test
CUDA_VISIBLE_DEVICES=$GPU python3 scripts/11b_critic.py --stem $T --critic qwen7b --variant a 2>&1 | quiet | grep -v "Loading weights" | tail -n 4
if [ "${SKIP_API:-0}" != 1 ]; then
    python3 scripts/11b_critic.py --stem $T --critic gpt-4.1-mini --variant a --stage $CRITIC_STAGE --stage-cap 3.5 2>&1 | quiet | tail -n 4
fi
for stem in $STEMS; do
    OMP_NUM_THREADS=2 python3 scripts/12_stop_eval.py --stem $stem --eval-stem ${stem}_test --policy cars --critics $CRITICS 2>&1 | quiet
done

# same model as judge and critic (function level, GPT-4.1-mini), if its test judgments exist
if [ -f results/curves_fn_gpt41mini_lexical_test.parquet ] && [ "${SKIP_API:-0}" != 1 ]; then
    for feats in lexical full; do
        python3 scripts/11_trajectories.py --level fn --tag gpt41mini --features $feats --eval-split test --workers 40 2>&1 | quiet | head -n 1
    done
    python3 scripts/11b_critic.py --stem fn_gpt41mini_lexical_test,fn_gpt41mini_full_test --critic gpt-4.1-mini --variant a \
        --stage $CRITIC_STAGE --stage-cap 3.5 2>&1 | quiet | tail -n 2
    for feats in lexical full; do
        OMP_NUM_THREADS=2 python3 scripts/12_stop_eval.py --stem fn_gpt41mini_$feats --eval-stem fn_gpt41mini_${feats}_test --policy cars \
            --critics gpt_a 2>&1 | quiet
    done
fi

echo "== 6. packed test episodes and figures"
python3 scripts/14_export_episodes.py --split test 2>&1 | quiet | tail -n 2
python3 scripts/21_final_figures.py --split test 2>&1 | quiet | tail -n 1
python3 scripts/22_results_tables.py 2>&1 | quiet | tail -n 1
echo "test run finished $(date -Is)"
