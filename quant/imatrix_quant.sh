#!/usr/bin/env bash
# Importance matrix from the calibration text on the bf16 model, then imatrix quants of it.
# usage: quant/imatrix_quant.sh BF16.gguf CALIB.txt QUANT...      (e.g. Q4_K_M Q5_K_M IQ4_XS)
# Out: next to the bf16: <name>.imatrix.gguf and <name>-<QUANT>-imat.gguf.
# Env: ENGINE, BF16_NGL (default 30), DEV (default CUDA1), CTX (default 512, llama-imatrix's chunk size).
set -euo pipefail
cd "$(dirname "$0")/.."
bf16=${1:?usage: imatrix_quant.sh BF16.gguf CALIB.txt QUANT...}; calib=${2:?calib}; shift 2
(( $# )) || { echo "name at least one quant type" >&2; exit 1; }
ENGINE=${ENGINE:-$HOME/llm_coder/llm/engines/llama.cpp-current/bin}
for f in "$bf16" "$calib"; do [[ -f $f ]] || { echo "missing $f" >&2; exit 1; }; done
for b in llama-imatrix llama-quantize; do [[ -x $ENGINE/$b ]] || { echo "no $b in $ENGINE" >&2; exit 1; }; done
export LD_LIBRARY_PATH=${CONDA_PREFIX:-$HOME/.devbox/conda/envs/salve}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
stem=${bf16%.gguf}; stem=${stem%-BF16}; stem=${stem%-bf16}
imat=$stem.imatrix.gguf
if [[ -s $imat ]]; then
  echo "== imatrix exists: $imat"
else
  echo "== imatrix from $calib -> $imat"
  "$ENGINE/llama-imatrix" -m "$bf16" -f "$calib" -o "${imat%.gguf}.part.gguf" -c "${CTX:-512}" -ngl "${BF16_NGL:-30}" \
    -dev "${DEV:-CUDA1}" -fa on
  mv "${imat%.gguf}.part.gguf" "$imat"
fi
for q in "$@"; do
  dst=$stem-$q-imat.gguf
  [[ -f $dst ]] && { echo "== exists: $dst"; continue; }
  echo "== quantize $q -> $dst"
  "$ENGINE/llama-quantize" --imatrix "$imat" "$bf16" "$dst.part" "$q"
  mv "$dst.part" "$dst"
done
echo "== done"
