#!/usr/bin/env bash
# The noise floor of a writer replay (A/A): the doctor writes again from SOURCE's stored notes with every seed + OFFSET
# (label AA), paired with FIRST, an earlier writer replay of the same notes; FIRST's seed 0 judged again under a new
# label (no cached verdicts); the fact before and after each gate rewrite of AA; and a probe: PROBE_IDS replayed twice with one seed, to see whether the replies repeat.
# Judge 1 scores fact right only. Then idles:
#   devbox serve research-noise --llm local -- env SERVE_DEV=CUDA2 scripts/research_noise.sh
# Env: SOURCE (research-dev-hop), FIRST (research-dev-hop-write), AA (research-dev-hop-write-aa), OFFSET (100),
#      PROBE_IDS (5 dev ids), MODEL, SERVE_DEV (CUDA1), PORT (8098), JUDGE_ID (deepseek-v4.1-flash).
set -euo pipefail
export SERVE_RESTARTS=${SERVE_RESTARTS:-3}
cd "$(dirname "$0")/.."

SOURCE=${SOURCE:-research-dev-hop}
FIRST=${FIRST:-research-dev-hop-write}
AA=${AA:-research-dev-hop-write-aa}
REJUDGE=$FIRST-rj0
OFFSET=${OFFSET:-100}
PROBE_IDS=${PROBE_IDS:-rs-tx-01,rs-tx-05,rs-dx-01,rs-dx-05,rs-rk-01}
MODEL=${MODEL:-models/local/Reasoning-Medical-27B/27c875dd14ac20e977bdb9a0ef49ba96cdfce935/Reasoning-Medical-27B-Q5_K_M-imat.gguf}
PORT=${PORT:-8098}
JUDGE_ID=${JUDGE_ID:-deepseek-v4.1-flash}
res=eval/results/research
ev() { python -I eval/research_eval.py "$@"; }

server_var() { # <id> <URL|KEY> -> value of LLM_SERVER_<ID>_<what>
    local name
    name=LLM_SERVER_$(tr '[:lower:]' '[:upper:]' <<<"$1" | sed 's/[^A-Z0-9]/_/g')_$2
    printf '%s' "${!name:-}"
}

replays() {
    local log=work/serve-noise.log url=http://127.0.0.1:$PORT/v1
    echo "== serve $MODEL on ${SERVE_DEV:-CUDA1} :$PORT -> $log"
    echo "--- $(date -Is) serve $MODEL on ${SERVE_DEV:-CUDA1}" >> "$log"
    scripts/serve.sh "$MODEL" "$PORT" >> "$log" 2>&1 &
    local spid=$!
    trap 'kill $spid 2>/dev/null; wait $spid 2>/dev/null || true; trap - RETURN' RETURN
    for _ in $(seq 1 120); do
        curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
        kill -0 $spid 2>/dev/null || { echo "llama-server died:"; tail -20 "$log"; return 1; }
        sleep 5
    done
    curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server not healthy after 10 min"; tail -20 "$log"; return 1; }
    local p
    for p in 1 2; do
        echo "== probe $p: $PROBE_IDS, seeds + 200"
        ev replay --role writer --source "$SOURCE" --label research-probe-$p --split dev --gate --ids "$PROBE_IDS" \
            --seed-offset 200 --url "$url" || return 1
    done
    echo "== probe: identical replies?"
    ev same --label research-probe-2 --base research-probe-1 || return 1
    echo "== replay writer of $SOURCE -> $AA, seeds + $OFFSET"
    ev replay --role writer --source "$SOURCE" --label "$AA" --split dev --gate --seed-offset "$OFFSET" --url "$url" || return 1
}

run() {
    echo "== check prerequisites"
    for tool in python curl; do
        command -v "$tool" >/dev/null || { echo "missing $tool on PATH" >&2; return 1; }
    done
    [[ -f $MODEL ]] || { echo "no model $MODEL" >&2; return 1; }
    for l in "$SOURCE" "$FIRST"; do
        [[ -d $res/$l ]] || { echo "no traces of $l" >&2; return 1; }
    done
    local judge_url judge_key
    judge_url=$(server_var "$JUDGE_ID" URL)
    [[ -n $judge_url ]] || { echo "no server URL for JUDGE_ID=$JUDGE_ID (not started with --llm?)" >&2; return 1; }
    judge_key=$(server_var "$JUDGE_ID" KEY)
    curl -sS -m 120 "${judge_url%/v1}/health" >/dev/null || { echo "judge does not answer /health" >&2; return 1; }
    local jargs=(--judge-url "$judge_url" ${judge_key:+--judge-key-file "$judge_key"})
    local judge=("${jargs[@]}" --fact-only)

    replays || return 1
    echo "== $REJUDGE: $FIRST's seed 0 traces under a new label (no cached verdicts)"
    mkdir -p "$res/$REJUDGE/seed0"
    cp -n "$res/$FIRST"/seed0/*.json "$res/$REJUDGE/seed0/"
    echo "== score $REJUDGE and $AA with $JUDGE_ID (fact only)"
    ev score --label "$REJUDGE" "${judge[@]}" || return 1
    ev score --label "$AA" "${judge[@]}" || return 1
    echo "== $AA: fact before and after each gate rewrite"
    ev gate-fact --label "$AA" "${jargs[@]}" || return 1
    echo "== judge again on identical answers"
    ev same --label "$REJUDGE" --base "$FIRST" || return 1
    echo "== report $AA vs $FIRST"
    # FIRST predates the records (no provenance): the report prints what differs and pairs them anyway.
    ev report --label "$AA" --base "$FIRST" --split dev --fact-only --allow-diff || return 1
}

if run; then echo "== done"; else echo "== failed (rc $?)"; fi
echo "== idling until devbox serve stop research-noise"
exec sleep infinity
