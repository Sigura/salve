#!/usr/bin/env bash
# Scores fact right only (one judge call a trace) on rows whose traces are still being written, every few minutes,
# until each row's service has finished its traces (its log says "== score with" or "== failed"); then idles so the
# service is not restarted.
# The full score (quality) of the row's own service reuses these verdicts. Run as a --llm service:
#   devbox serve research-facts --llm local -- env LABELS="research-retry research-hop" scripts/research_fact_follow.sh
# Env: LABELS (required; the service log of label L is .devbox/logs/salve-serve-L.log), JUDGE_ID
#      (deepseek-v4.1-flash), EVERY (seconds between passes, 300).
set -euo pipefail
cd "$(dirname "$0")/.."

JUDGE_ID=${JUDGE_ID:-deepseek-v4.1-flash}
EVERY=${EVERY:-300}
[[ -n ${LABELS:-} ]] || { echo "set LABELS" >&2; exit 2; }
var=LLM_SERVER_$(tr '[:lower:]' '[:upper:]' <<<"$JUDGE_ID" | sed 's/[^A-Z0-9]/_/g')
url_var=${var}_URL key_var=${var}_KEY
url=${!url_var:-} key=${!key_var:-}
[[ -n $url ]] || { echo "no server URL for JUDGE_ID=$JUDGE_ID (not started with --llm?)" >&2; exit 1; }
for l in $LABELS; do
    [[ -d eval/results/research/$l ]] || { echo "no traces for $l" >&2; exit 1; }
done

ended() { grep -qE '== score with|== failed' ".devbox/logs/salve-serve-$1.log" 2>/dev/null; }
left=$LABELS
while [[ -n $left ]]; do
    next=""
    for l in $left; do
        # Decide before scoring, so the last pass after a row's end still scores its last traces.
        if ended "$l"; then fin=1; else fin=0; fi
        echo "-- $(date +%H:%M) fact pass on $l"
        python -I eval/research_eval.py score --label "$l" --fact-only --judge-url "$url" ${key:+--judge-key-file "$key"}
        [[ $fin == 1 ]] || next+=" $l"
    done
    left=${next# }
    [[ -z $left ]] || sleep "$EVERY"
done
echo "== done (facts of $LABELS)"
echo "== idling"
exec sleep infinity
