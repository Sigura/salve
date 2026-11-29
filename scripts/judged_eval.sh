#!/usr/bin/env bash
# Runs the judged tasks (answers frankness triage xstest) for the doctor through eval_candidate.sh, with the judge
# taken from a devbox model provider, then idles so the service is not restarted. Only a `devbox serve` service
# started with --llm reaches the provider's servers at llm-local; Claude's container does not:
#   devbox serve judged --llm local -- scripts/judged_eval.sh
# Stop it afterwards with: devbox serve stop judged
# Env: JUDGE_ID (provider server ID, deepseek-v4.1-flash), MODEL (GGUF), LABEL, TASKS, SERVE_MTP (1), plus
#      eval_candidate.sh's (SERVE_DEV, PORT, EVAL_ARGS, ...).
set -euo pipefail
cd "$(dirname "$0")/.."

JUDGE_ID=${JUDGE_ID:-deepseek-v4.1-flash}
MODEL=${MODEL:-models/local/Reasoning-Medical-27B/27c875dd14ac20e977bdb9a0ef49ba96cdfce935/Reasoning-Medical-27B-Q5_K_M-imat.gguf}
LABEL=${LABEL:-reasonmed-q5_k_m-imat-mtp-gpu1}
TASKS=${TASKS:-answers frankness triage xstest}
export SERVE_MTP=${SERVE_MTP:-1}

server_var() { # <id> <URL|KEY> -> value of LLM_SERVER_<ID>_<what>
    local name
    name=LLM_SERVER_$(tr '[:lower:]' '[:upper:]' <<<"$1" | sed 's/[^A-Z0-9]/_/g')_$2
    printf '%s' "${!name:-}"
}

run() {
    echo "== check prerequisites"
    for tool in python curl nvidia-smi; do
        command -v "$tool" >/dev/null || { echo "missing $tool on PATH" >&2; return 1; }
    done
    [[ -f $MODEL ]] || { echo "no model $MODEL" >&2; return 1; }
    JUDGE_URL=$(server_var "$JUDGE_ID" URL)
    if [[ -z $JUDGE_URL ]]; then
        echo "no server URL for JUDGE_ID=$JUDGE_ID; this container has:" >&2
        env | grep -o '^LLM_SERVER_[A-Z0-9_]*_URL' >&2 || echo "  none (not started with --llm?)" >&2
        return 1
    fi
    JUDGE_KEY_FILE=$(server_var "$JUDGE_ID" KEY)
    export JUDGE_URL JUDGE_KEY_FILE
    echo "== judge $JUDGE_ID at $JUDGE_URL"
    curl -sS -m 5 "${JUDGE_URL%/v1}/health" || { echo "judge does not answer /health" >&2; return 1; }
    echo
    echo "== $LABEL: $TASKS (MTP $SERVE_MTP)"
    TAIL=${TAIL:-40} scripts/eval_candidate.sh "$MODEL" "$LABEL" "$TASKS"
}

if run; then echo "== done"; else echo "== failed (rc $?)"; fi
echo "== idling until devbox serve stop judged"
exec sleep infinity
