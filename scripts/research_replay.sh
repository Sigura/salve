#!/usr/bin/env bash
# Replays one role of the research loop on a label's stored traces, one arm per entry of ARMS, on one served doctor;
# scores each arm with the judge, prints the report of each arm against the first, then idles:
#   devbox serve research-replay --llm local -- env SERVE_DEV=CUDA3 SOURCE=research-dev-retry GATE=1 \
#       ARMS="research-dev-write research-dev-draft:research-none-dev" scripts/research_replay.sh
# Env: SOURCE (the label replayed), ARMS (space-separated LABEL[:DRAFT_FROM][@READER_ID]: DRAFT_FROM a --no-research
#      label whose answers are the drafts, READER_ID a provider server ID whose model takes ROLE: writes the notes, or with ROLE=writer the answers), ROLE (writer), SPLIT (dev), GATE=1, RULES (a rules folder), MODEL, SERVE_DEV (CUDA1),
#      PORT (8097), SERVE_RESTARTS (3, as in research_eval.sh), JUDGE_ID (deepseek-v4.1-flash),
#      JUDGE=later (replays only; score later with JUDGE=only),
#      FACT_ONLY=1 (score and report fact right only: one judge call per answer),
#      REASONS=1 with JUDGE=only (judge again, keeping the reasons, the cited sentences of each arm's scored answers
#      with an unsupported one, into reasons.jsonl; no report).
set -euo pipefail
export SERVE_RESTARTS=${SERVE_RESTARTS:-3}
cd "$(dirname "$0")/.."

SOURCE=${SOURCE:?SOURCE: the label to replay}
ARMS=${ARMS:?ARMS: one or more LABEL or LABEL:DRAFT_FROM}
ROLE=${ROLE:-writer}
SPLIT=${SPLIT:-dev}
MODEL=${MODEL:-models/local/Reasoning-Medical-27B/27c875dd14ac20e977bdb9a0ef49ba96cdfce935/Reasoning-Medical-27B-Q5_K_M-imat.gguf}
PORT=${PORT:-8097}
JUDGE_ID=${JUDGE_ID:-deepseek-v4.1-flash}
JUDGE=${JUDGE:-now}

server_var() { # <id> <URL|KEY> -> value of LLM_SERVER_<ID>_<what>
    local name
    name=LLM_SERVER_$(tr '[:lower:]' '[:upper:]' <<<"$1" | sed 's/[^A-Z0-9]/_/g')_$2
    printf '%s' "${!name:-}"
}

replays() {
    local log=work/serve-replay-$SOURCE.log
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
    local arm label draft rid
    for arm in $ARMS; do
        rid=""
        [[ $arm == *@* ]] && rid=${arm#*@}
        arm=${arm%%@*}
        label=${arm%%[:@]*}
        draft=""
        [[ $arm == *:* ]] && draft=${arm#*:}
        local reader=() rkey
        if [[ -n $rid ]]; then
            rkey=$(server_var "$rid" KEY)
            reader=(--"$ROLE"-url "$(server_var "$rid" URL)" ${rkey:+--"$ROLE"-key-file "$rkey"})
        fi
        echo "== replay $ROLE of $SOURCE -> $label${draft:+ (drafts from $draft)}${rid:+ ($ROLE $rid)}"
        python -I eval/research_eval.py replay --role "$ROLE" --source "$SOURCE" --label "$label" --split "$SPLIT" \
            --url "http://127.0.0.1:$PORT/v1" $([[ ${GATE:-0} == 1 ]] && echo --gate) ${RULES:+--rules "$RULES"} \
            ${draft:+--draft-from "$draft"} "${reader[@]}" || return 1
    done
}

run() {
    echo "== check prerequisites"
    for tool in python curl; do
        command -v "$tool" >/dev/null || { echo "missing $tool on PATH" >&2; return 1; }
    done
    [[ -f $MODEL ]] || { echo "no model $MODEL" >&2; return 1; }
    [[ -d eval/results/research/$SOURCE ]] || { echo "no traces of $SOURCE" >&2; return 1; }
    [[ -z ${RULES:-} || -d $RULES ]] || { echo "no rules folder $RULES" >&2; return 1; }
    local arm rid rurl
    for arm in $ARMS; do
        if [[ $arm == *@* ]]; then
            rid=${arm#*@}
            rurl=$(server_var "$rid" URL)
            [[ -n $rurl ]] || { echo "no server URL for $ROLE $rid (not started with --llm?)" >&2; return 1; }
            curl -sS -m 120 "${rurl%/v1}/health" >/dev/null || { echo "$ROLE $rid does not answer /health" >&2; return 1; }
        fi
        arm=${arm%%@*}
        [[ $arm != *:* || -d eval/results/research/${arm#*:} ]] || { echo "no drafts label ${arm#*:}" >&2; return 1; }
    done
    local judge_url="" judge_key=""
    if [[ $JUDGE != later ]]; then
        judge_url=$(server_var "$JUDGE_ID" URL)
        [[ -n $judge_url ]] || { echo "no server URL for JUDGE_ID=$JUDGE_ID (not started with --llm?)" >&2; return 1; }
        judge_key=$(server_var "$JUDGE_ID" KEY)
        curl -sS -m 120 "${judge_url%/v1}/health" >/dev/null || { echo "judge does not answer /health" >&2; return 1; }
    fi
    if [[ $JUDGE != only ]]; then replays || return 1; fi
    [[ $JUDGE == later ]] && { echo "== replays done; score with JUDGE=only"; return 0; }
    local first=""
    for arm in $ARMS; do
        echo "== score ${arm%%[:@]*} with $JUDGE_ID"
        python -I eval/research_eval.py score --label "${arm%%[:@]*}" --judge-url "$judge_url" \
            ${judge_key:+--judge-key-file "$judge_key"} $([[ ${FACT_ONLY:-0} == 1 ]] && echo --fact-only) \
            $([[ ${REASONS:-0} == 1 ]] && echo --reasons) || return 1
        [[ ${REASONS:-0} == 1 ]] && continue
        echo "== report ${arm%%[:@]*}"
        python -I eval/research_eval.py report --label "${arm%%[:@]*}" --split "$SPLIT" ${first:+--base "$first"} \
            $([[ ${FACT_ONLY:-0} == 1 ]] && echo --fact-only) || return 1
        first=${first:-${arm%%[:@]*}}
    done
}

if run; then echo "== done"; else echo "== failed (rc $?)"; fi
echo "== idling until devbox serve stop research-replay"
exec sleep infinity
