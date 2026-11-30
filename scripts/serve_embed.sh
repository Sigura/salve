#!/usr/bin/env bash
# Start llama-server with the embedding model for the chat page's search (SALVE_EMBED_URL=http://127.0.0.1:8089/v1).
# usage: scripts/serve_embed.sh [PORT=8089]
# Env: ENGINE (llama.cpp bin dir), SERVE_DEV (default CUDA1, next to the doctor: ~0.4 GB),
#      SERVE_SLEEP_SEC (default 600; -1 = never): idle seconds before the model leaves the GPU, as in serve.sh.
set -euo pipefail
port=${1:-8089}
ENGINE=${ENGINE:-$HOME/llm_coder/llm/engines/llama.cpp-current/bin}
dev=${SERVE_DEV:-CUDA1}
sleep_sec=${SERVE_SLEEP_SEC:-600}
cd "$(dirname "$0")/.."
model=$(ls models/nomic-ai__nomic-embed-text-v1.5-GGUF/*/nomic-embed-text-v1.5.Q8_0.gguf 2>/dev/null | head -n 1)
[[ -x $ENGINE/llama-server ]] || { echo "no llama-server in $ENGINE" >&2; exit 1; }
[[ -n $model ]] || { echo "no embedding model: python -I scripts/download.py nomic-ai/nomic-embed-text-v1.5-GGUF nomic-embed-text-v1.5.Q8_0.gguf" >&2; exit 1; }
export LD_LIBRARY_PATH=${CONDA_PREFIX:-$HOME/.devbox/conda/envs/salve}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
echo "serving $model on :$port dev=$dev sleep-idle=${sleep_sec}s (embeddings)"
exec "$ENGINE/llama-server" -m "$model" --alias embed --host 127.0.0.1 --port "$port" -c 8192 --kv-unified-per-slot 2048 -b 2048 -ub 2048 \
  -ngl 999 -dev "$dev" --embedding --pooling mean --fit off --sleep-idle-seconds "$sleep_sec"
