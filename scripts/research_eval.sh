#!/usr/bin/env bash
# The research eval end to end: serves the doctor, runs eval/research_eval.py (3 seeds on the held-out questions),
# scores the traces with the judge from a devbox model provider, prints the report, then idles so the service is not
# restarted. Only a `devbox serve` service started with --llm reaches the provider's servers:
#   devbox serve research-eval --llm local -- scripts/research_eval.sh
# Stop it afterwards with: devbox serve stop research-eval
# Env: LABEL (research-base), SPLIT (heldout), SEEDS (3), MODEL (GGUF), SERVE_DEV (CUDA1), PORT (8097),
#      SERVE_RESTARTS (3: restarts of a llama-server that exits mid-run; the run redoes the question it lost),
#      JUDGE_ID (provider server ID, deepseek-v4.1-flash), BASE (a label to compare with in the report),
#      JUDGE=later: run the traces only, without the judge; score and report afterwards with JUDGE=only,
#      GATE=1 (the loop with its gate), REVIEWER_ID (a provider server ID: that model reviews the answers),
#      NO_RESEARCH=1 (the control row: the doctor's plain chat answer, no search), RULES (a rules folder instead of
#      salve/rules, e.g. a candidate under salve/rules-candidates), KEEP (merged hits kept for the reader, 8),
#      PLAN_PROMPT (a file whose text replaces the planner's prompt), SEARCH_ONLY=1 (each run stops after the search:
#      reference found only, no answer, so no scoring), HOP_PICK=1 (instead of the run: the doctor picks papers from
#      the citation-hop pool of LABEL's stored dev runs, `research_eval.py hop-pick`; run `retrieval` first; no judge),
#      HOP=1 (the loop with the citation hop: the model picks 2 papers the kept ones cite or are cited by),
#      SUBS=1 (a broad question is split into sub-questions, each searched and read on its own),
#      ROUNDS=2 (a second planning round: the planner sees its queries, their hit counts and the kept titles),
#      FACT_ONLY=1 (the judge scores fact right only), FACT_PROMPT=numeric (the fact judge's tolerance rule for numbers),
#      QUESTIONS (a jsonl of {id, question} run instead of the set: traces only, use with JUDGE=later),
#      REVERSE=1 (the runs in reverse order: a second service on the same LABEL meets the first in the middle),
#      SEED_OFFSET (each run samples with its seed plus this; the trace keeps the seed for pairing: an A/A row),
#      TAPE (a recording of the search in eval/results/research/tapes/TAPE/; TAPE_MODE=replay, the default, serves the
#      search from it only; TAPE_MODE=record asks the hosts for what it lacks and keeps the answers),
#      ANSWER_ID (a provider server ID: that model answers instead of the served doctor; no doctor is served, use
#      with NO_RESEARCH=1 for a model alone).
set -euo pipefail
export SERVE_RESTARTS=${SERVE_RESTARTS:-3}
cd "$(dirname "$0")/.."

LABEL=${LABEL:-research-base}
SPLIT=${SPLIT:-heldout}
SEEDS=${SEEDS:-3}
MODEL=${MODEL:-models/local/Reasoning-Medical-27B/27c875dd14ac20e977bdb9a0ef49ba96cdfce935/Reasoning-Medical-27B-Q5_K_M-imat.gguf}
PORT=${PORT:-8097}
JUDGE_ID=${JUDGE_ID:-deepseek-v4.1-flash}
JUDGE=${JUDGE:-now}

server_var() { # <id> <URL|KEY> -> value of LLM_SERVER_<ID>_<what>
    local name
    name=LLM_SERVER_$(tr '[:lower:]' '[:upper:]' <<<"$1" | sed 's/[^A-Z0-9]/_/g')_$2
    printf '%s' "${!name:-}"
}

run() {
    echo "== check prerequisites"
    for tool in python curl; do
        command -v "$tool" >/dev/null || { echo "missing $tool on PATH" >&2; return 1; }
    done
    [[ -n ${ANSWER_ID:-} || -f $MODEL ]] || { echo "no model $MODEL" >&2; return 1; }
    [[ -f eval/data/research.jsonl ]] || { echo "no eval/data/research.jsonl" >&2; return 1; }
    [[ $JUDGE == now || $JUDGE == later || $JUDGE == only ]] || { echo "JUDGE must be now, later or only" >&2; return 1; }
    [[ -z ${RULES:-} || -d $RULES ]] || { echo "no rules folder $RULES" >&2; return 1; }
    [[ -z ${PLAN_PROMPT:-} || -f $PLAN_PROMPT ]] || { echo "no planner prompt file $PLAN_PROMPT" >&2; return 1; }
    [[ ${SEARCH_ONLY:-0} != 1 && ${HOP_PICK:-0} != 1 ]] || JUDGE=later
    local judge_url="" judge_key=""
    if [[ $JUDGE != later ]]; then
        judge_url=$(server_var "$JUDGE_ID" URL)
        [[ -n $judge_url ]] || { echo "no server URL for JUDGE_ID=$JUDGE_ID (not started with --llm?)" >&2; return 1; }
        judge_key=$(server_var "$JUDGE_ID" KEY)
        curl -sS -m 120 "${judge_url%/v1}/health" >/dev/null || { echo "judge does not answer /health" >&2; return 1; }
    fi
    local reviewer=()
    if [[ -n ${REVIEWER_ID:-} ]]; then
        local rurl rkey
        rurl=$(server_var "$REVIEWER_ID" URL)
        [[ -n $rurl ]] || { echo "no server URL for REVIEWER_ID=$REVIEWER_ID" >&2; return 1; }
        rkey=$(server_var "$REVIEWER_ID" KEY)
        curl -sS -m 120 "${rurl%/v1}/health" >/dev/null || { echo "reviewer does not answer /health" >&2; return 1; }
        reviewer=(--reviewer-url "$rurl" --reviewer-model "$REVIEWER_ID" ${rkey:+--reviewer-key-file "$rkey"})
    fi
    if [[ $JUDGE != only ]]; then run_traces || return 1; fi
    [[ $JUDGE == later ]] && { [[ ${HOP_PICK:-0} == 1 ]] || echo "== traces done; score with JUDGE=only"; return 0; }
    echo "== score with $JUDGE_ID"
    python -I eval/research_eval.py score --label "$LABEL" --judge-url "$judge_url" ${judge_key:+--judge-key-file "$judge_key"} \
        $([[ ${FACT_ONLY:-0} == 1 ]] && echo --fact-only) ${FACT_PROMPT:+--fact-prompt "$FACT_PROMPT"}
    echo "== report"
    python -I eval/research_eval.py report --label "$LABEL" --split "$SPLIT" ${BASE:+--base "$BASE"} \
        $([[ ${FACT_ONLY:-0} == 1 ]] && echo --fact-only)
}

run_traces() {
    curl -sS -m 60 -o /dev/null "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=aspirin&format=json&pageSize=1" \
        || { echo "Europe PMC unreachable from this container" >&2; return 1; }

    local url="http://127.0.0.1:$PORT/v1" key=""
    if [[ -n ${ANSWER_ID:-} ]]; then
        url=$(server_var "$ANSWER_ID" URL)
        [[ -n $url ]] || { echo "no server URL for ANSWER_ID=$ANSWER_ID (not started with --llm?)" >&2; return 1; }
        key=$(server_var "$ANSWER_ID" KEY)
        echo "== answers from $ANSWER_ID ($url), no doctor served"
    else
        local log=work/serve-$LABEL.log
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
    fi

    if [[ ${HOP_PICK:-0} == 1 ]]; then
        echo "== hop-pick $LABEL"
        python -I eval/research_eval.py hop-pick --label "$LABEL" --url "$url"
        return
    fi
    echo "== run $LABEL ($SPLIT, $SEEDS seeds)"
    python -I eval/research_eval.py run --label "$LABEL" --url "$url" ${key:+--key-file "$key"} --seeds "$SEEDS" --split "$SPLIT" \
        $([[ ${GATE:-0} == 1 ]] && echo --gate) $([[ ${NO_RESEARCH:-0} == 1 ]] && echo --no-research) \
        ${RULES:+--rules "$RULES"} ${KEEP:+--keep "$KEEP"} ${PLAN_PROMPT:+--plan-prompt "$PLAN_PROMPT"} \
        $([[ ${SEARCH_ONLY:-0} == 1 ]] && echo --search-only) $([[ ${HOP:-0} == 1 ]] && echo --hop) \
        $([[ ${SUBS:-0} == 1 ]] && echo --subs) ${ROUNDS:+--rounds "$ROUNDS"} ${QUESTIONS:+--questions "$QUESTIONS"} \
        $([[ ${REVERSE:-0} == 1 ]] && echo --reverse) ${SEED_OFFSET:+--seed-offset "$SEED_OFFSET"} \
        ${TAPE:+--tape "$TAPE" --tape-mode "${TAPE_MODE:-replay}"} \
        "${reviewer[@]}" || return 1
}

if run; then echo "== done"; else echo "== failed (rc $?)"; fi
echo "== idling until devbox serve stop research-eval"
exec sleep infinity
