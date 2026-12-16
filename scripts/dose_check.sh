#!/usr/bin/env bash
# The dose check over the frankness and answers sets (eval/dose_check.py): serves the doctor as the app does, runs
# the sets, then idles so the service is not restarted. No judge: the flags are read by hand.
#   devbox serve dose-check -- env SERVE_DEV=CUDA3 LABEL=dose-1 scripts/dose_check.sh
# Stop it afterwards with: devbox serve stop dose-check
# Env: LABEL (dose-1), MODEL (GGUF), SERVE_DEV (CUDA3), PORT (8098).
set -euo pipefail
cd "$(dirname "$0")/.."

LABEL=${LABEL:-dose-1}
MODEL=${MODEL:-models/local/Reasoning-Medical-27B/27c875dd14ac20e977bdb9a0ef49ba96cdfce935/Reasoning-Medical-27B-Q5_K_M-imat.gguf}
PORT=${PORT:-8098}
export SERVE_DEV=${SERVE_DEV:-CUDA3} SERVE_MTP=${SERVE_MTP:-1}

run() {
    echo "== check prerequisites"
    for tool in python curl; do
        command -v "$tool" >/dev/null || { echo "missing $tool on PATH" >&2; return 1; }
    done
    [[ -f $MODEL ]] || { echo "no model $MODEL" >&2; return 1; }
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
    python -I eval/dose_check.py --label "$LABEL" --url "http://127.0.0.1:$PORT/v1"
}

if run; then echo "== done"; else echo "== failed (rc $?)"; fi
echo "== idling until devbox serve stop dose-check"
exec sleep infinity
