#!/usr/bin/env bash
# Second fact judge on copies of two rows (<label>@<suffix>, seed folders linked), so the usual judge's scores stay.
# Scores BASE's copy at once, waits for WAIT_LOG's end marker if given, then scores LABEL's copy and reports the pair.
# Run as a --llm service:
#   devbox serve research-q38 --llm local -- env LABEL=research-none-ds-dev BASE=research-none-dev \
#       WAIT_LOG=.devbox/logs/salve-serve-research-none-ds.log scripts/research_judge2.sh
# Env: LABEL, BASE (required), JUDGE_ID (provider server, qwen3.8-27b; also the model name sent), SUFFIX (q38),
#      SPLIT (dev), WAIT_LOG.
set -euo pipefail
cd "$(dirname "$0")/.."

[[ -n ${LABEL:-} && -n ${BASE:-} ]] || { echo "set LABEL and BASE" >&2; exit 2; }
JUDGE_ID=${JUDGE_ID:-qwen3.8-27b}
SUFFIX=${SUFFIX:-q38}
SPLIT=${SPLIT:-dev}
var=LLM_SERVER_$(tr '[:lower:]' '[:upper:]' <<<"$JUDGE_ID" | sed 's/[^A-Z0-9]/_/g')
url_var=${var}_URL key_var=${var}_KEY
url=${!url_var:-} key=${!key_var:-}
if [[ -z $url ]]; then
    echo "no server URL for JUDGE_ID=$JUDGE_ID ($url_var); servers this service sees:" >&2
    env | grep -oE '^LLM_SERVER_[A-Z0-9_]+_URL' >&2 || echo "  none" >&2
    exit 1
fi
res=eval/results/research

copy() { # <label>: <label>@SUFFIX with the seed folders linked
    local src=$res/$1 dst=$res/$1@$SUFFIX s
    [[ -d $src ]] || { echo "no traces for $1" >&2; return 1; }
    mkdir -p "$dst"
    for s in "$src"/seed*; do ln -sfn "../$1/$(basename "$s")" "$dst/$(basename "$s")"; done
}
score() {
    echo "== $(date +%H:%M) fact score $1@$SUFFIX with $JUDGE_ID"
    python -I eval/research_eval.py score --label "$1@$SUFFIX" --fact-only --judge-url "$url" \
        --judge-model "$JUDGE_ID" ${key:+--judge-key-file "$key"}
}

run() {
    # The waited log is appended to on every restart: only lines written after this starts count.
    local start=0
    [[ -n ${WAIT_LOG:-} ]] && start=$(wc -l < "$WAIT_LOG")
    copy "$BASE" && score "$BASE" || return 1
    if [[ -n ${WAIT_LOG:-} ]]; then
        echo "-- waiting for the end of $WAIT_LOG after line $start"
        until tail -n +$((start + 1)) "$WAIT_LOG" | grep -qE '^== (done|failed)'; do sleep 60; done
        tail -n +$((start + 1)) "$WAIT_LOG" | grep -qE '^== done' || { echo "$WAIT_LOG failed" >&2; return 1; }
    fi
    copy "$LABEL" && score "$LABEL" || return 1
    python -I eval/research_eval.py report --fact-only --split "$SPLIT" --label "$LABEL@$SUFFIX" --base "$BASE@$SUFFIX"
}

if run; then echo "== done (judge 2 on $BASE, $LABEL)"; else echo "== failed"; exit 1; fi
echo "== idling"
exec sleep infinity
