#!/usr/bin/env bash
# Replays, summaries, figures, slide text and deck, from cached judgments (CPU only).
set -euo pipefail
export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu
cd /workspace
for cfg in "file lexical" "file full" "fn lexical" "fn full"; do
    set -- $cfg
    python3 scripts/06_replay.py --level "$1" --tag qwen7b --features "$2" --workers 48 > "logs/06_$1_qwen7b_$2.log" 2>&1
    python3 scripts/09_summary.py --stem "$1_qwen7b_$2" > "logs/09_$1_qwen7b_$2.log" 2>&1
done
# smaller judges: file level, weak prior only (they feed the "where reading helps" panel)
for tag in qwen1.5b qwen3b; do
    if [ "$(ls data/judge/$tag/yesno 2>/dev/null | wc -l)" -ge 312 ]; then
        python3 scripts/06_replay.py --level file --tag "$tag" --features lexical --workers 48 \
            --policies rank_read,cascade,gar,cars,cars_read_only > "logs/06_file_${tag}_lexical.log" 2>&1
        python3 scripts/09_summary.py --stem "file_${tag}_lexical" > "logs/09_file_${tag}_lexical.log" 2>&1
    fi
done
python3 scripts/07_figures.py > logs/07_figures.log 2>&1
python3 scripts/10_slide_text.py > logs/10_slide_text.log 2>&1
python3 scripts/08_build_deck.py > logs/08_deck.log 2>&1
tail -3 logs/08_deck.log
