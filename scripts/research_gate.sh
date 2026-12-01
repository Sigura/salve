#!/usr/bin/env bash
# Replays the gate over a label's stored answers against the judge's per-sentence verdicts, then idles:
#   devbox serve research-gate --llm local -- scripts/research_gate.sh
# Env: LABEL (research-base), SPLIT (heldout), JUDGE_ID (deepseek-v4.1-flash). Output: work/gate-<label>.txt
set -euo pipefail
cd "$(dirname "$0")/.."

LABEL=${LABEL:-research-base}
SPLIT=${SPLIT:-heldout}
JUDGE_ID=${JUDGE_ID:-deepseek-v4.1-flash}
var=LLM_SERVER_$(tr '[:lower:]' '[:upper:]' <<<"$JUDGE_ID" | sed 's/[^A-Z0-9]/_/g')
url_var=${var}_URL key_var=${var}_KEY
out=work/gate-$LABEL.txt

if [[ -z ${!url_var:-} ]]; then
    echo "no server URL for JUDGE_ID=$JUDGE_ID (not started with --llm?)" >&2
elif echo "== gate replay over $LABEL ($SPLIT) -> $out" &&
    python -I eval/research_eval.py gate --label "$LABEL" --split "$SPLIT" --judge-url "${!url_var}" \
        ${!key_var:+--judge-key-file "${!key_var}"} > "$out" 2>&1; then
    echo "== done"; cat "$out"
else
    echo "== failed (rc $?)"; [[ -f $out ]] && tail -20 "$out"
fi
echo "== idling until devbox serve stop research-gate"
exec sleep infinity
