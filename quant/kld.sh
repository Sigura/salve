#!/usr/bin/env bash
# KL divergence of a quant against the bf16 model on held-out text (llama-perplexity), printed as one JSON line and
# saved to work/quant/kld-<label>.json. The bf16 logits are computed once per text and reused.
# usage: quant/kld.sh BF16.gguf QUANT.gguf TEXT LABEL
# Resumable: a label whose JSON exists is skipped (delete it to measure again).
# Env: ENGINE, BF16_NGL (layers of the bf16 on the GPU, default 30: 54 GB does not fit 24), DEV (default CUDA1), CTX (2048).
set -euo pipefail
cd "$(dirname "$0")/.."
bf16=${1:?usage: kld.sh BF16.gguf QUANT.gguf TEXT LABEL}; quant=${2:?quant}; text=${3:?text}; label=${4:?label}
ENGINE=${ENGINE:-$HOME/llm_coder/llm/engines/llama.cpp-current/bin}
dev=${DEV:-CUDA1}; ctx=${CTX:-2048}
for f in "$bf16" "$quant" "$text"; do [[ -f $f ]] || { echo "missing $f" >&2; exit 1; }; done
[[ -x $ENGINE/llama-perplexity ]] || { echo "no llama-perplexity in $ENGINE" >&2; exit 1; }
export LD_LIBRARY_PATH=${CONDA_PREFIX:-$HOME/.devbox/conda/envs/salve}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p work/quant
out=work/quant/kld-$label.json
if [[ -s $out ]]; then echo "== exists: $out"; cat "$out"; exit 0; fi
base=work/quant/logits-$(basename "$bf16" .gguf)-$(basename "$text" .txt).bin
if [[ ! -s $base ]]; then
  echo "== bf16 logits -> $base"
  "$ENGINE/llama-perplexity" -m "$bf16" -f "$text" -c "$ctx" -ngl "${BF16_NGL:-30}" -dev "$dev" -fa on \
    --kl-divergence-base "$base.part" > "work/quant/logits-$label.log" 2>&1 || { tail -20 "work/quant/logits-$label.log"; exit 1; }
  mv "$base.part" "$base"
fi
log=work/quant/kld-$label.log
echo "== KLD $quant -> $log"
"$ENGINE/llama-perplexity" -m "$quant" -c "$ctx" -ngl 999 -dev "$dev" -fa on \
  --kl-divergence-base "$base" --kl-divergence > "$log" 2>&1 || { tail -20 "$log"; exit 1; }
python -I - "$log" "$label" "$quant" > "$out.part" <<'PY'
import json, re, sys
log, label, quant = sys.argv[1:]
text = open(log).read()
def num(name):
    m = re.search(rf"^{re.escape(name)}:\s*(-?[0-9.]+)", text, re.M)
    if not m:
        sys.exit(f"no '{name}' in {log}")
    return float(m.group(1))
print(json.dumps({"label": label, "quant": quant, "kld_mean": num("Mean    KLD"), "kld_p99": num("99.0%   KLD"),
                  "same_top_p": num("Same top p")}))
PY
mv "$out.part" "$out"
cat "$out"
