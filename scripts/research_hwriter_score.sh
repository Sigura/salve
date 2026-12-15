#!/usr/bin/env bash
# Scores the held-out writer check (A = research-hop-write, the doctor; B = research-hop-write-ds, deepseek) unattended,
# in the order committed in docs/results/research-2026-12-03.md: judge 1 fact only on both arms and judge 2 (Qwen3.8)
# fact only in parallel, then judge 1 full (quality) on seed 0 of both arms. Waits for the replay's end in WAIT_LOG
# first and for each judge's /health before using it; a judge that drops mid-scoring is waited for and the step resumed.
#   devbox serve research-hscore --llm local -- scripts/research_hwriter_score.sh
# Env: WAIT_LOG (.devbox/logs/salve-serve-research-hwriter.log), JUDGE_ID (deepseek-v4.1-flash),
#      JUDGE2_ID (qwen3.8-27b), TRIES (4: attempts per scoring step).
set -euo pipefail
cd "$(dirname "$0")/.."

A=research-hop-write B=research-hop-write-ds SPLIT=heldout
WAIT_LOG=${WAIT_LOG:-.devbox/logs/salve-serve-research-hwriter.log}
JUDGE_ID=${JUDGE_ID:-deepseek-v4.1-flash}
JUDGE2_ID=${JUDGE2_ID:-qwen3.8-27b}
TRIES=${TRIES:-4}
res=eval/results/research
j2log=work/research-hwriter-judge2.log

server_var() { # <id> <URL|KEY> -> value of LLM_SERVER_<ID>_<what>
    local name
    name=LLM_SERVER_$(tr '[:lower:]' '[:upper:]' <<<"$1" | sed 's/[^A-Z0-9]/_/g')_$2
    printf '%s' "${!name:-}"
}

wait_health() { # <url> <name>
    local said=""
    until curl -sf -m 30 "${1%/v1}/health" >/dev/null; do
        [[ -n $said ]] || { echo "-- $(date +%H:%M) $2 does not answer /health; waiting"; said=1; }
        sleep 60
    done
    [[ -z $said ]] || echo "-- $(date +%H:%M) $2 answers again"
}

# The replay log is appended to on every start: only what follows its last start counts.
replay_state() {
    awk '/^== check prerequisites/ { s = "running" } /^== done/ { s = "done" } /^== failed/ { s = "failed" }
         END { print (s ? s : "none") }' "$WAIT_LOG"
}

score_step() { # <label> [--fact-only]: retried while the judge comes and goes; resumable
    local try
    for ((try = 1; try <= TRIES; try++)); do
        wait_health "$url" "$JUDGE_ID"
        echo "== $(date +%H:%M) judge 1 score $1 ${2:-full} (try $try)"
        python -I eval/research_eval.py score --label "$1" --judge-url "$url" ${key:+--judge-key-file "$key"} ${2:-} \
            && return 0
        sleep 120
    done
    echo "score $1 failed $TRIES times" >&2
    return 1
}

run() {
    echo "-- check prerequisites"
    command -v curl >/dev/null || { echo "missing curl" >&2; return 1; }
    [[ -f $WAIT_LOG ]] || { echo "no log $WAIT_LOG" >&2; return 1; }
    url=$(server_var "$JUDGE_ID" URL) key=$(server_var "$JUDGE_ID" KEY)
    url2=$(server_var "$JUDGE2_ID" URL)
    [[ -n $url && -n $url2 ]] || { echo "no server URL for $JUDGE_ID or $JUDGE2_ID (not started with --llm local?)" >&2; return 1; }
    local l
    for l in $A $B; do
        [[ -d $res/$l/seed0 && -d $res/$l-s0/seed0 ]] || { echo "no traces or seed-0 copy for $l" >&2; return 1; }
    done

    echo "-- $(date +%H:%M) waiting for the replay to end ($WAIT_LOG)"
    local state
    while state=$(replay_state); [[ $state == running ]]; do sleep 60; done
    [[ $state == done ]] || { echo "replay state: $state" >&2; return 1; }
    echo "-- $(date +%H:%M) replay done"

    echo "-- $(date +%H:%M) judge 2 in the background, once it answers -> $j2log"
    (wait_health "$url2" "$JUDGE2_ID"
     exec env LABEL=$B BASE=$A SPLIT=$SPLIT JUDGE_ID="$JUDGE2_ID" scripts/research_judge2.sh) > "$j2log" 2>&1 &
    j2=$!

    score_step $A --fact-only && score_step $B --fact-only || return 1
    echo "== $(date +%H:%M) judge 1 fact right, B against A"
    python -I eval/research_eval.py report --fact-only --split $SPLIT --label $B --base $A || return 1

    score_step $A-s0 && score_step $B-s0 || return 1
    echo "== $(date +%H:%M) judge 1 full on seed 0, B against A"
    python -I eval/research_eval.py report --split $SPLIT --label $B-s0 --base $A-s0 || return 1

    echo "-- $(date +%H:%M) waiting for judge 2"
    until grep -qE '^== (done|failed)' "$j2log"; do
        kill -0 $j2 2>/dev/null || break
        sleep 60
    done
    if kill -0 $j2 2>/dev/null; then kill $j2; fi
    echo "== judge 2 log tail"
    tail -25 "$j2log"
    grep -q '^== done' "$j2log"
}

if run; then echo "== done"; else echo "== failed (rc $?)"; fi
echo "-- idling until devbox serve stop research-hscore"
exec sleep infinity
