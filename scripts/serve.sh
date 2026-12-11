#!/usr/bin/env bash
# Start llama-server for one GGUF on GPU 1 with the flags the stack will use for `doctor`.
# usage: scripts/serve.sh MODEL.gguf [PORT=8087] [CTX=16384] [extra llama-server args...]
# Env: ENGINE (llama.cpp bin dir), SERVE_DEV (default CUDA1), SERVE_REASONING_BUDGET (default 0 = thinking off),
#      SERVE_MTP=1: speculative decoding with the model's own MTP layer (needs nextn tensors in the GGUF; one slot),
#      SERVE_SLEEP_SEC (default 600; -1 = never): idle seconds before the weights and KV leave the GPU (~0.4 GB stays);
#      the next completion reloads them, /health and /models do not.
#      SERVE_RESTARTS (default 0): restart llama-server this many times when it exits (eval services; a run waits
#      for /health and redoes the question it lost).
#      SERVE_DEV=auto: start on the GPU with the most free memory, if it holds the GGUF plus SERVE_EXTRA_MB (default
#      2560: KV cache, compute buffers), else wait for one. llama-server reloads a sleeping model on the same GPU, so
#      every SERVE_CHECK_SEC (30) while it sleeps: when that GPU no longer has room and another has, it restarts
#      there; when it exits (a failed wake is an abort), it starts again on a GPU that has room.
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
  -ngl 999 -t 8 -tb 8 -fa on -ctk q8_0 -ctv q8_0 --parallel 1 --jinja
  --reasoning-format deepseek --reasoning-budget "$budget" --fit off --sleep-idle-seconds "$sleep_sec" "${spec[@]}" "$@")
child=
trap '[[ -n $child ]] && kill "$child" 2>/dev/null; wait; exit 143' TERM INT

if [[ $dev == auto ]]; then
    command -v nvidia-smi > /dev/null || { echo "SERVE_DEV=auto needs nvidia-smi" >&2; exit 1; }
    need=$(( $(stat -c %s "$model") / 1048576 + ${SERVE_EXTRA_MB:-2560} ))
    check=${SERVE_CHECK_SEC:-30}
    free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1"; }
    # the GPU index with the most free MiB if at least $1, else nothing
    pick() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
        awk -F', ' -v n="$1" '$2 >= n && $2 > best { best = $2; i = $1 } END { if (i != "") print i }'; }
    asleep() { curl -sf -m 5 "http://127.0.0.1:$port/props" | grep -q '"is_sleeping": *true'; }
    while true; do
        gpu=$(pick "$need")
        if [[ -z $gpu ]]; then
            [[ -n ${waiting:-} ]] || echo "--- $(date -Is) no GPU has $need MiB free; checking every ${check}s"
            waiting=1
            sleep "$check" & child=$!; wait "$child"; child=; continue
        fi
        waiting=
        echo "--- $(date -Is) llama-server on GPU $gpu ($(free_mb "$gpu") MiB free, needs $need)"
        "$ENGINE/llama-server" -dev "CUDA$gpu" "${args[@]}" &
        child=$!
        while kill -0 "$child" 2>/dev/null; do
            sleep "$check" & wait $! || true
            kill -0 "$child" 2>/dev/null && asleep || continue
            # asleep it still holds ~0.4 GB of its own GPU, so that GPU needs that much less
            (( $(free_mb "$gpu") + 512 >= need )) && continue
            other=$(pick "$need")
            [[ -n $other && $other != "$gpu" ]] || continue
            echo "--- $(date -Is) GPU $gpu has $(free_mb "$gpu") MiB free while asleep, GPU $other has room; moving"
            kill "$child"
        done
        rc=0
        wait "$child" || rc=$?
        child=
        echo "--- $(date -Is) llama-server exited (rc $rc)"
        sleep 5
    done
fi

args=(-dev "$dev" "${args[@]}")
restarts=${SERVE_RESTARTS:-0}
(( restarts > 0 )) || exec "$ENGINE/llama-server" "${args[@]}"
for (( i = 0; ; i++ )); do
    "$ENGINE/llama-server" "${args[@]}" &
    child=$!
    rc=0
    wait "$child" || rc=$?
    (( i < restarts )) || { echo "llama-server exited (rc $rc), no restarts left" >&2; exit "$rc"; }
    echo "--- $(date -Is) llama-server exited (rc $rc); restart $(( i + 1 ))/$restarts in 10 s"
    sleep 10
done
