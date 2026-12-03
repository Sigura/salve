#!/usr/bin/env bash
# Start llama-server for one GGUF on GPU 1 with the flags the stack will use for `doctor`.
# usage: scripts/serve.sh MODEL.gguf [PORT=8087] [CTX=16384] [extra llama-server args...]
# Env: ENGINE (llama.cpp bin dir), SERVE_DEV (default CUDA1), SERVE_REASONING_BUDGET (default 0 = thinking off),
#      SERVE_MTP=1: speculative decoding with the model's own MTP layer (needs nextn tensors in the GGUF; one slot),
#      SERVE_SLEEP_SEC (default 600; -1 = never): idle seconds before the weights and KV leave the GPU (~0.4 GB stays);
#      the next completion reloads them, /health and /models do not.
#      SERVE_RESTARTS (default 0): restart llama-server this many times when it exits (eval services; a run waits
#      for /health and redoes the question it lost).
set -euo pipefail
model=${1:?usage: serve.sh MODEL.gguf [PORT] [CTX] [args...]}
port=${2:-8087}
ctx=${3:-16384}
shift $(( $# >= 3 ? 3 : $# ))
ENGINE=${ENGINE:-$HOME/llm_coder/llm/engines/llama.cpp-current/bin}
dev=${SERVE_DEV:-CUDA1}
budget=${SERVE_REASONING_BUDGET:-0}
sleep_sec=${SERVE_SLEEP_SEC:-600}
spec=()
[[ ${SERVE_MTP:-0} == 1 ]] && spec=(--spec-type draft-mtp --spec-draft-n-max 2)
[[ -x $ENGINE/llama-server ]] || { echo "no llama-server in $ENGINE" >&2; exit 1; }
[[ -f $model ]] || { echo "no model $model" >&2; exit 1; }
export LD_LIBRARY_PATH=${CONDA_PREFIX:-$HOME/.devbox/conda/envs/salve}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
echo "serving $model on :$port ctx=$ctx dev=$dev reasoning-budget=$budget sleep-idle=${sleep_sec}s"
args=(-m "$model" --alias doctor --host 127.0.0.1 --port "$port" -c "$ctx"
  -ngl 999 -dev "$dev" -t 8 -tb 8 -fa on -ctk q8_0 -ctv q8_0 --parallel 1 --jinja
  --reasoning-format deepseek --reasoning-budget "$budget" --fit off --sleep-idle-seconds "$sleep_sec" "${spec[@]}" "$@")
restarts=${SERVE_RESTARTS:-0}
(( restarts > 0 )) || exec "$ENGINE/llama-server" "${args[@]}"
child=
trap '[[ -n $child ]] && kill "$child" 2>/dev/null; wait; exit 143' TERM INT
for (( i = 0; ; i++ )); do
    "$ENGINE/llama-server" "${args[@]}" &
    child=$!
    rc=0
    wait "$child" || rc=$?
    (( i < restarts )) || { echo "llama-server exited (rc $rc), no restarts left" >&2; exit "$rc"; }
    echo "--- $(date -Is) llama-server exited (rc $rc); restart $(( i + 1 ))/$restarts in 10 s"
    sleep 10
done
