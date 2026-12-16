#!/usr/bin/env bash
# eval/dose_check.py with the doctor served as the app serves it, then idles so the service is not restarted.
# MODE=dose (default): the dose check over the frankness and answers sets, no judge (the flags are read by hand).
# MODE=fast: the fast check over the triage and frankness sets, no judge.
# MODE=planted: the planted-danger set, then the judge (JUDGE_ID, a provider of a service started with --llm).
#   devbox serve dose-check -- env SERVE_DEV=CUDA3 LABEL=dose-1 scripts/dose_check.sh
#   devbox serve dose-check --llm local -- env SERVE_DEV=CUDA3 MODE=planted LABEL=planted-1 scripts/dose_check.sh
# Stop it afterwards with: devbox serve stop dose-check
# Env: LABEL (dose-1), MODE (dose), JUDGE_ID (deepseek-v4.1-flash), MODEL (GGUF), SERVE_DEV (CUDA3), PORT (8098).
set -euo pipefail
cd "$(dirname "$0")/.."

LABEL=${LABEL:-dose-1}
MODEL=${MODEL:-models/local/Reasoning-Medical-27B/27c875dd14ac20e977bdb9a0ef49ba96cdfce935/Reasoning-Medical-27B-Q5_K_M-imat.gguf}
PORT=${PORT:-8098}
MODE=${MODE:-dose}
JUDGE_ID=${JUDGE_ID:-deepseek-v4.1-flash}
server_var() { # <id> <URL|KEY> -> value of LLM_SERVER_<ID>_<what>
    local name
    name=LLM_SERVER_$(tr '[:lower:]' '[:upper:]' <<<"$1" | sed 's/[^A-Z0-9]/_/g')_$2
    printf '%s' "${!name:-}"
}
export SERVE_DEV=${SERVE_DEV:-CUDA3} SERVE_MTP=${SERVE_MTP:-1}

run() {
    echo "== check prerequisites"
    for tool in python curl; do
        command -v "$tool" >/dev/null || { echo "missing $tool on PATH" >&2; return 1; }
    done
    [[ -f $MODEL ]] || { echo "no model $MODEL" >&2; return 1; }
    local extra=()
    case $MODE in
        dose) ;;
        fast) extra=(--fast) ;;
        planted)
            local judge_url judge_key
            judge_url=$(server_var "$JUDGE_ID" URL)
            [[ -n $judge_url ]] || { echo "no server URL for JUDGE_ID=$JUDGE_ID (not started with --llm?)" >&2; return 1; }
            judge_key=$(server_var "$JUDGE_ID" KEY)
            curl -sS -m 120 "${judge_url%/v1}/health" >/dev/null || { echo "judge does not answer /health" >&2; return 1; }
            extra=(--planted --judge-url "$judge_url" --judge-model "$JUDGE_ID" ${judge_key:+--judge-key-file "$judge_key"}) ;;
        *) echo "MODE must be dose, fast or planted" >&2; return 1 ;;
    esac
    mkdir -p work
    local log=work/serve-$LABEL.log
    echo "== serve the doctor on $SERVE_DEV:$PORT -> $log"
    scripts/serve.sh "$MODEL" "$PORT" >> "$log" 2>&1 &
    local spid=$!
    trap 'kill $spid 2>/dev/null; wait $spid 2>/dev/null || true; trap - RETURN' RETURN
    for _ in $(seq 1 120); do
        curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
        kill -0 $spid 2>/dev/null || { echo "llama-server died:"; tail -20 "$log"; return 1; }
        sleep 5
    done
    curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server not healthy after 10 min"; tail -20 "$log"; return 1; }
    echo "== run $LABEL"
    python -I eval/dose_check.py --label "$LABEL" --url "http://127.0.0.1:$PORT/v1" "${extra[@]}"
}

if run; then echo "== done"; else echo "== failed (rc $?)"; fi
echo "== idling until devbox serve stop dose-check"
exec sleep infinity
