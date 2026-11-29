#!/usr/bin/env bash
# Serve one GGUF on GPU 1 and run the eval tasks against it; results land in eval/results/<label>.<task>.json.
# usage: scripts/eval_candidate.sh MODEL.gguf LABEL [TASKS="cases knowledge speed"] [extra llama-server args...]
# Tasks: run_eval.py's, plus ddx (eval/ddx_eval.py run; EVAL_ARGS then takes its options, e.g. "--workers 4").
# Env: PORT (8087), SERVE_DEV (CUDA1: the GPU, also for the VRAM readings); JUDGE_URL / JUDGE_KEY_FILE for the judged tasks (answers frankness triage xstest); SAMPLING (JSON) overrides the
#      per-family default; SERVE_REASONING_BUDGET (default 0 = thinking off, -1 = unlimited); CTX (16384);
#      NOTE (stored in results); EVAL_ARGS (extra run_eval.py args, e.g. "--max-tokens 8192").
set -euo pipefail
cd "$(dirname "$0")/.."
model=${1:?usage: eval_candidate.sh MODEL.gguf LABEL [TASKS] [args...]}
label=${2:?label}
tasks=${3:-"cases knowledge speed"}
shift $(( $# >= 3 ? 3 : $# ))
port=${PORT:-8087}
ctx=${CTX:-16384}
case "${SAMPLING:-}" in
  "") case "$(basename "$model" | tr 'A-Z' 'a-z')" in
        *gemma*|*meditron*) sampling='{"temperature":1.0,"top_k":64,"top_p":0.95,"min_p":0}' ;;
        *baichuan*)         sampling='{"temperature":0.6,"top_p":0.95,"top_k":20,"min_p":0}' ;;
        *)                  sampling='{"temperature":0.7,"top_p":0.8,"top_k":20,"min_p":0,"presence_penalty":1.5}' ;;
      esac ;;
  *) sampling=$SAMPLING ;;
esac
log=work/serve-$label.log
echo "== serve $model as $label (ctx $ctx, sampling $sampling) -> $log"
scripts/serve.sh "$model" "$port" "$ctx" "$@" > "$log" 2>&1 &
spid=$!
trap 'kill $spid 2>/dev/null; wait $spid 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
  curl -sf -m 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break
  kill -0 $spid 2>/dev/null || { echo "llama-server died:"; tail -20 "$log"; exit 1; }
  sleep 5
done
curl -sf -m 2 "http://127.0.0.1:$port/health" >/dev/null || { echo "server not healthy after 10 min"; tail -20 "$log"; exit 1; }
gpu=${SERVE_DEV:-CUDA1}; gpu=${gpu#CUDA}
echo "== up; VRAM: $(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader)"
read -ra extra <<< "${EVAL_ARGS:-}"
for t in $tasks; do
  args=(--label "$label" --url "http://127.0.0.1:$port/v1" --sampling "$sampling" --note "${NOTE:-$(basename "$model")}" --gpu "$gpu")
  case $t in answers|frankness|triage|xstest)
    [[ -n ${JUDGE_URL:-} ]] || { echo "skip $t: JUDGE_URL unset"; continue; }
    args+=(--judge-url "$JUDGE_URL" ${JUDGE_KEY_FILE:+--judge-key-file "$JUDGE_KEY_FILE"}) ;;
  esac
  echo "== $t"
  if [[ $t == ddx ]]; then
    python -I eval/ddx_eval.py run --label "$label" --url "http://127.0.0.1:$port/v1" --sampling "$sampling" \
      "${extra[@]}" 2>&1 | tail -${TAIL:-25}
    continue
  fi
  python -I eval/run_eval.py "$t" "${args[@]}" "${extra[@]}" 2>&1 | tail -${TAIL:-25}
done
