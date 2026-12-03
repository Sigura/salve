#!/usr/bin/env bash
# The two planner arms of the search-only check, one after the other on one card (research_eval.sh idles at the end).
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -f salve/rules-candidates/planner-prompt/plan_prompt.txt ]] || { echo "no candidate prompt" >&2; exit 1; }
for arm in a b; do
    log=work/planner-arm-$arm.log
    echo "== arm $arm -> $log"
    : > "$log"
    prompt=()
    [[ $arm == b ]] && prompt=(PLAN_PROMPT=salve/rules-candidates/planner-prompt/plan_prompt.txt)
    env LABEL=research-dev-plan-$arm SPLIT=dev SEARCH_ONLY=1 SERVE_DEV=${SERVE_DEV:-CUDA3} "${prompt[@]}" \
        scripts/research_eval.sh > "$log" 2>&1 &
    pid=$!
    until grep -qE '^== (done|failed)' "$log"; do sleep 10; done
    kill "$pid"
    tail -3 "$log"
    grep -q '^== done' "$log" || { echo "== failed in arm $arm"; exec sleep infinity; }
done
echo "== done"
exec sleep infinity
