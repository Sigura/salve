#!/usr/bin/env bash
# Convert the downloaded MeditronFO safetensors (or REPO's) to a bf16 GGUF, then quantize it (default Q4_K_M).
# usage: scripts/convert_meditron.sh [QUANT...]          (e.g. Q4_K_M Q6_K)
# Out: models/local/Gemma-3-27B-MeditronFO/<rev>/Gemma-3-27B-MeditronFO-{BF16,QUANT}.gguf. The bf16 stays on disk for
# the KLD check; finished files are dropped from the page cache (60 GiB free RAM holds one 54 GB file at a time).
# Env: VENV (python with torch+transformers, default work/convert-venv), ENGINE (llama.cpp bin dir),
#      REPO (pinned safetensors repo, default EPFLiGHT/Gemma-3-27B-MeditronFO; out name = its last part).
set -euo pipefail
cd "$(dirname "$0")/.."
repo=${REPO:-EPFLiGHT/Gemma-3-27B-MeditronFO}
name=${repo#*/}
quants=("$@"); (( ${#quants[@]} )) || quants=(Q4_K_M)
VENV=${VENV:-work/convert-venv}
ENGINE=${ENGINE:-$HOME/llm_coder/llm/engines/llama.cpp-current/bin}
conv=work/llama.cpp-src/convert_hf_to_gguf.py
echo "== prerequisites"
[[ -x $VENV/bin/python ]] || { echo "no venv $VENV (torch + transformers, see work/llama.cpp-src/requirements)" >&2; exit 1; }
[[ -f $conv ]] || { echo "no $conv" >&2; exit 1; }
[[ -x $ENGINE/llama-quantize ]] || { echo "no llama-quantize in $ENGINE" >&2; exit 1; }
rev=$(python -I -c 'import json,sys; print(json.load(open("docs/hf-pins.json"))[sys.argv[1]]["sha"])' "$repo")
src=models/${repo//\//__}/$rev
want=$(python -I -c 'import json,sys; print(len(json.load(open("docs/hf-pins.json"))[sys.argv[1]]["files"]))' "$repo")
have=$(awk -F'\t' -v r="$repo" -v v="$rev" '$1==r && $2==v' models/versions.tsv 2>/dev/null | cut -f3 | sort -u | wc -l)
(( have == want )) || { echo "$repo: $have of $want files verified in models/versions.tsv; run scripts/download_all.sh first" >&2; exit 1; }
out=models/local/$name/$rev
mkdir -p "$out"
export LD_LIBRARY_PATH=${CONDA_PREFIX:-$HOME/.devbox/conda/envs/salve}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
drop() { python -I -c 'import os,sys
for p in sys.argv[1:]:
    fd=os.open(p,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)' "$@"; }
bf16=$out/$name-BF16.gguf
if [[ -f $bf16 ]]; then
  echo "== bf16 exists: $bf16"
else
  echo "== convert to bf16 -> $bf16"
  "$VENV/bin/python" "$conv" "$src" --outtype bf16 --outfile "$bf16.part"
  mv "$bf16.part" "$bf16"
  drop "$src"/*.safetensors "$bf16"
fi
for q in "${quants[@]}"; do
  dst=$out/$name-$q.gguf
  [[ -f $dst ]] && { echo "== $q exists: $dst"; continue; }
  echo "== quantize $q -> $dst"
  "$ENGINE/llama-quantize" "$bf16" "$dst.part" "$q"
  mv "$dst.part" "$dst"
  drop "$bf16" "$dst"
done
echo "== done"
ls -la "$out"
