#!/usr/bin/env bash
# Checks support judges against a label's hand-labelled cited sentences (support_labels.jsonl), then idles:
#   devbox serve research-sjcheck --llm local -- env LABEL=research-dev-retry-sj VARIANTS=base,quote,think \
#       scripts/research_support_check.sh
# Env: LABEL, VARIANTS (of research_eval.SUPPORT_JUDGES), JUDGE_ID (deepseek-v4.1-flash), WORKERS (2).
set -euo pipefail
cd "$(dirname "$0")/.."

LABEL=${LABEL:?LABEL: the label with support_labels.jsonl}
VARIANTS=${VARIANTS:-base,quote,think}
JUDGE_ID=${JUDGE_ID:-deepseek-v4.1-flash}

server_var() { # <id> <URL|KEY> -> value of LLM_SERVER_<ID>_<what>
    local name
    name=LLM_SERVER_$(tr '[:lower:]' '[:upper:]' <<<"$1" | sed 's/[^A-Z0-9]/_/g')_$2
    printf '%s' "${!name:-}"
}

run() {
    echo "== check prerequisites"
    command -v python >/dev/null || { echo "missing python on PATH" >&2; return 1; }
    [[ -f eval/results/research/$LABEL/support_labels.jsonl ]] || { echo "no support_labels.jsonl in $LABEL" >&2; return 1; }
    local judge_url judge_key
    judge_url=$(server_var "$JUDGE_ID" URL)
    [[ -n $judge_url ]] || { echo "no server URL for JUDGE_ID=$JUDGE_ID (not started with --llm?)" >&2; return 1; }
    judge_key=$(server_var "$JUDGE_ID" KEY)
    curl -sS -m 120 "${judge_url%/v1}/health" >/dev/null || { echo "judge does not answer /health" >&2; return 1; }
    echo "== support-check $LABEL: $VARIANTS with $JUDGE_ID"
    python -I eval/research_eval.py support-check --label "$LABEL" --variants "$VARIANTS" --judge-url "$judge_url" \
        ${judge_key:+--judge-key-file "$judge_key"} --workers "${WORKERS:-2}"
}

if run; then echo "== done"; else echo "== failed (rc $?)"; fi
echo "== idling until devbox serve stop"
exec sleep infinity
