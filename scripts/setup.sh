#!/usr/bin/env bash
# Check every piece salve needs and, without --check, fetch or build what is missing; ends with one row per piece.
# usage: scripts/setup.sh [--check]        (make setup / make status; exit 1 when a piece is missing or failed)
# Fixes, in order: pip package; CUDA libs (devbox-conda update); pinned weights (scripts/download_all.sh, hours,
# resumable); llama.cpp source, convert venv and transformers 5 (work/); MeditronFO Q4_K_M and ReasonMed bf16 (CPU,
# ~1 h each); ReasonMed calibration text (serves the downloaded Q4_K_M on :8090) and imatrix quants incl. the doctor's
# Q5_K_M (GPU, ~3 h). Not fixed, only reported: the llama.cpp engine (llm_coder builds it) and the running services
# (doctor, embeddings, judge, salve-server). 'silent' = no HTTP reply from where this runs: a service in another
# devbox container is not reachable from the dev container, so check those from the host.
# Env: ENGINE (llama.cpp bin dir), SERVE_DEV / DEV (GPU for the calibration server / imatrix; default the GPU with
#      the most free memory if it has 20 GB),
#      JUDGE_URL (default http://llm-local:8080/v1), SALVE_ENV (default ~/.config/salve/env).
set -euo pipefail
cd "$(dirname "$0")/.."
fix=1
[[ ${1:-} == --check ]] && fix=0
ENGINE=${ENGINE:-$HOME/llm_coder/llm/engines/llama.cpp-current/bin}
export ENGINE LD_LIBRARY_PATH=${CONDA_PREFIX:-$HOME/.devbox/conda/envs/salve}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
SALVE_ENV=${SALVE_ENV:-$HOME/.config/salve/env}
JUDGE_URL=${JUDGE_URL:-http://llm-local:8080/v1}
for t in python curl git awk; do command -v "$t" >/dev/null || { echo "missing tool: $t" >&2; exit 1; }; done
mkdir -p work/setup
rows=()
row() { rows+=("$1"$'\t'"$2"$'\t'"$3"); printf '  %-7s %-28s %s\n' "$2" "$1" "$3"; }
step() { echo "== $(date +%H:%M) $*"; }
# run NAME CMD...: the fix's output goes to work/setup/NAME.log
run() { local log=work/setup/$1.log; shift; echo "   running: $* (log: $log)"; "$@" > "$log" 2>&1; }

pin() { python -I -c 'import json,sys; print(json.load(open("docs/hf-pins.json"))[sys.argv[1]]["sha"])' "$1"; }
med=EPFLiGHT/Gemma-3-27B-MeditronFO
rm_repo=EpistemeAI/Reasoning-Medical-27B
med_out=models/local/Gemma-3-27B-MeditronFO/$(pin $med)
rm_out=models/local/Reasoning-Medical-27B/$(pin $rm_repo)
rm_bf16=$rm_out/Reasoning-Medical-27B-BF16.gguf
calib=work/quant/calib-reasonmed.txt
calib_model_repo=mradermacher/Reasoning-Medical-27B-GGUF
calib_model=models/${calib_model_repo//\//__}/$(pin $calib_model_repo)/Reasoning-Medical-27B.Q4_K_M.gguf
imat_quants=(Q5_K_M Q4_K_M IQ4_XS)
conv_src=work/llama.cpp-src
conv_venv=work/convert-venv
conv_pkgs=(Jinja2==3.1.6 numpy==2.4.6 protobuf==4.25.9 safetensors==0.8.0 sentencepiece==0.2.3 tokenizers==0.22.2
  transformers==4.57.6)
envval() { if [[ -f $SALVE_ENV ]]; then sed -n "s/^$1=//p" "$SALVE_ENV" | tail -n 1 | sed "s|^~|$HOME|"; fi; }
up() { curl -s -o /dev/null -m 5 "$1"; }

step "python package"
pkg_ok() { python -c 'import salve.server, numpy, pytest' 2>/dev/null; }
if pkg_ok; then row "python package" ok "salve, numpy, pytest import"
elif (( fix )) && run pip python -m pip install -q -e '.[dev,quant]' && pkg_ok; then row "python package" fixed "pip install -e .[dev,quant]"
else row "python package" missing "pip install -e '.[dev,quant]' (work/setup/pip.log)"; fi

step "llama.cpp engine"
engine_ver() { local out; if out=$("$ENGINE/llama-server" --version 2>&1); then sed -n 's/.*(build \([0-9]*\).*/\1/p' <<< "$out"; fi; }
build=
missing_bins=$(for b in llama-server llama-quantize llama-imatrix; do [[ -x $ENGINE/$b ]] || echo -n "$b "; done)
if [[ -n $missing_bins ]]; then
  row "llama.cpp engine" missing "no ${missing_bins% } in $ENGINE (built by llm_coder)"
else
  build=$(engine_ver)
  st=ok
  if [[ -z $build ]] && (( fix )) && command -v devbox-conda >/dev/null && run conda devbox-conda update; then
    build=$(engine_ver)
    st=fixed
  fi
  if [[ -z $build ]]; then row "llama.cpp engine" failed "llama-server does not start: CUDA libs from environment.yaml (devbox-conda update)"
  else row "llama.cpp engine" $st "build $build in $ENGINE"; fi
fi

step "pinned weights (scripts/downloads.txt)"
weights_state() {
  python -I - <<'EOF'
import json
from pathlib import Path
pins = json.load(open("docs/hf-pins.json"))
for line in Path("scripts/downloads.txt").read_text().splitlines():
    if not line.strip() or line.lstrip().startswith("#"):
        continue
    repo, file = line.split()
    rec = pins[repo]
    files = list(rec["files"]) if file == "ALL" else [file]
    d = Path("models") / repo.replace("/", "__") / rec["sha"]
    have = sum((d / f).is_file() and (d / f).stat().st_size == rec["files"][f]["size"] for f in files)
    gb = sum(rec["files"][f]["size"] or 0 for f in files) / 1e9
    print(f"{repo}\t{have}\t{len(files)}\t{gb:.1f}")
EOF
}
state=$(weights_state)
before=$state
tried=0
if (( fix )) && awk -F'\t' '$2 != $3 {bad=1} END {exit !bad}' <<< "$state"; then
  run download scripts/download_all.sh -j 3 || echo "   download_all.sh failed: work/setup/download.log"
  state=$(weights_state)
  tried=1
fi
while IFS=$'\t' read -r repo have want gb; do
  if (( have == want )); then
    if awk -F'\t' -v r="$repo" '$1 == r && $2 != $3 {f=1} END {exit !f}' <<< "$before"; then row "weights $repo" fixed "$want files, $gb GB"
    else row "weights $repo" ok "$want files, $gb GB"; fi
  elif (( tried )); then row "weights $repo" failed "$have of $want files (work/setup/download.log, work/dl/)"
  else row "weights $repo" missing "$have of $want files, $gb GB (scripts/download_all.sh)"; fi
done <<< "$state"
weights_ok() { awk -F'\t' -v r="$1" '$1 == r {ok = $2 == $3} END {exit !ok}' <<< "$state"; }

step "conversion toolchain (work/)"
src_tag() { git -C $conv_src describe --tags --exact-match 2>/dev/null; }
if [[ -f $conv_src/convert_hf_to_gguf.py && -n $build && $(src_tag) == "b$build" ]]; then row "llama.cpp source" ok "$conv_src at b$build"
elif [[ -z $build ]]; then row "llama.cpp source" missing "needs the engine's build number"
elif [[ -e $conv_src && $(src_tag) == "b$build" ]]; then row "llama.cpp source" failed "$conv_src has no convert_hf_to_gguf.py (cut clone?): move it away and rerun"
elif [[ -e $conv_src ]]; then row "llama.cpp source" failed "$conv_src is at '$(src_tag)', the engine is b$build: move it away and rerun"
elif (( fix )) && run src git clone -q --depth 1 --branch "b$build" https://github.com/ggml-org/llama.cpp.git $conv_src; then
  row "llama.cpp source" fixed "cloned b$build"
else row "llama.cpp source" missing "git clone --branch b$build llama.cpp $conv_src"; fi

venv_ok() { $conv_venv/bin/python -c 'import torch, transformers, sentencepiece, safetensors' 2>/dev/null; }
make_venv() {
  python -m venv $conv_venv &&
    $conv_venv/bin/python -m pip install -q torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu &&
    $conv_venv/bin/python -m pip install -q "${conv_pkgs[@]}"
}
if venv_ok; then row "convert venv" ok "$conv_venv (torch, transformers 4)"
elif (( fix )) && run venv make_venv && venv_ok; then row "convert venv" fixed "$conv_venv"
else row "convert venv" missing "torch 2.15 cpu + transformers 4.57.6 in $conv_venv (work/setup/venv.log)"; fi

tf5_ok() { PYTHONPATH=work/tf5 $conv_venv/bin/python -c 'import transformers; assert transformers.__version__ == "5.24.1"' 2>/dev/null; }
if tf5_ok; then row "transformers 5 (Qwen3.5)" ok "work/tf5 5.24.1"
elif (( fix )) && venv_ok && run tf5 $conv_venv/bin/python -m pip install -q --target work/tf5 transformers==5.24.1 && tf5_ok; then
  row "transformers 5 (Qwen3.5)" fixed "work/tf5 5.24.1"
else row "transformers 5 (Qwen3.5)" missing "pip install --target work/tf5 transformers==5.24.1 (ReasonMed conversion)"; fi
toolchain_ok() { [[ -f $conv_src/convert_hf_to_gguf.py ]] && venv_ok; }

step "own quants (models/local/)"
f=$med_out/Gemma-3-27B-MeditronFO-Q4_K_M.gguf
if [[ -s $f ]]; then row "MeditronFO Q4_K_M" ok "$f"
elif (( fix )) && weights_ok $med && toolchain_ok; then
  if run meditron scripts/convert_meditron.sh; then row "MeditronFO Q4_K_M" fixed "$f"
  else row "MeditronFO Q4_K_M" failed "work/setup/meditron.log"; fi
else row "MeditronFO Q4_K_M" missing "scripts/convert_meditron.sh after its weights and the toolchain"; fi

if [[ -s $rm_bf16 ]]; then row "ReasonMed bf16" ok "$rm_bf16"
elif (( fix )) && weights_ok $rm_repo && toolchain_ok && tf5_ok; then
  if run reasonmed env PYTHONPATH=work/tf5 REPO=$rm_repo scripts/convert_meditron.sh; then row "ReasonMed bf16" fixed "$rm_bf16"
  else row "ReasonMed bf16" failed "work/setup/reasonmed.log"; fi
else row "ReasonMed bf16" missing "PYTHONPATH=work/tf5 REPO=$rm_repo scripts/convert_meditron.sh after its weights and the toolchain"; fi

# GPU with the most free memory when it has at least $1 MiB free, else nothing
free_gpu() {
  command -v nvidia-smi >/dev/null || return 0
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
    sort -t, -k2 -nr | awk -F', *' -v need="$1" 'NR == 1 && $2 >= need {print "CUDA" $1}'
}
gpu_note="no GPU with 20 GB free (set SERVE_DEV / DEV)"
make_calib() {
  local port=8090 pid i rc dev=${SERVE_DEV:-$(free_gpu 20000)}
  [[ -n $dev ]] || { echo "$gpu_note" >&2; return 1; }
  ! up "http://127.0.0.1:$port/health" || { echo "port $port is taken" >&2; return 1; }
  SERVE_DEV=$dev SERVE_SLEEP_SEC=-1 scripts/serve.sh "$calib_model" $port 8192 &
  pid=$!
  for (( i = 0; ; i++ )); do
    curl -sf -o /dev/null "http://127.0.0.1:$port/health" && break
    kill -0 $pid 2>/dev/null || { echo "llama-server exited" >&2; return 1; }
    (( i < 120 )) || { echo "llama-server not healthy after 10 min" >&2; kill $pid; return 1; }
    sleep 5
  done
  rc=0
  python -I quant/make_calib.py --url "http://127.0.0.1:$port" --out $calib --limit 150 || rc=$?
  kill $pid
  wait $pid
  return $rc
}
if [[ -s $calib ]]; then row "ReasonMed calibration text" ok "$calib"
elif (( fix )) && [[ -n $build && -f $calib_model ]]; then
  if run calib make_calib; then row "ReasonMed calibration text" fixed "$calib"
  else row "ReasonMed calibration text" failed "work/setup/calib.log"; fi
else row "ReasonMed calibration text" missing "quant/make_calib.py --limit 150 with $calib_model_repo Q4_K_M served"; fi

missing_quants=()
imat_ran=0
for q in "${imat_quants[@]}"; do [[ -s $rm_out/Reasoning-Medical-27B-$q-imat.gguf ]] || missing_quants+=("$q"); done
if (( fix && ${#missing_quants[@]} )) && [[ -n $build && -s $rm_bf16 && -s $calib ]]; then
  imat_ran=1
  imat_dev=${DEV:-$(free_gpu 20000)}
  if [[ -z $imat_dev ]]; then echo "   $gpu_note" > work/setup/imatrix.log
  else run imatrix env DEV="$imat_dev" quant/imatrix_quant.sh "$rm_bf16" $calib "${missing_quants[@]}" ||
    echo "   imatrix_quant.sh failed: work/setup/imatrix.log"; fi
fi
for q in "${imat_quants[@]}"; do
  label="ReasonMed $q imatrix"; [[ $q == Q5_K_M ]] && label="doctor: ReasonMed $q imatrix"
  f=$rm_out/Reasoning-Medical-27B-$q-imat.gguf
  if [[ -s $f ]]; then
    if [[ " ${missing_quants[*]} " == *" $q "* ]]; then row "$label" fixed "$f"; else row "$label" ok "$f"; fi
  elif (( imat_ran )); then row "$label" failed "work/setup/imatrix.log"
  else row "$label" missing "quant/imatrix_quant.sh $rm_bf16 $calib $q"; fi
done

step "services"
model_url=$(envval SALVE_MODEL_URL); model_url=${model_url:-http://127.0.0.1:8087/v1}
if up "${model_url%/v1}/health"; then row "doctor server" ok "${model_url%/v1}"
else row "doctor server" silent "${model_url%/v1}: make serve M=$rm_out/Reasoning-Medical-27B-Q5_K_M-imat.gguf"; fi

embed_url=$(envval SALVE_EMBED_URL)
if [[ -z $embed_url ]]; then row "embed server" off "SALVE_EMBED_URL not set in $SALVE_ENV (chat search off)"
elif up "${embed_url%/v1}/health"; then row "embed server" ok "${embed_url%/v1}"
else row "embed server" silent "${embed_url%/v1}: scripts/serve_embed.sh"; fi

if up "$JUDGE_URL/models"; then row "judge (deepseek)" ok "$JUDGE_URL"
else row "judge (deepseek)" silent "$JUDGE_URL: llm_coder's devbox service 'judge' (stack/scripts/llm-serve.sh)"; fi

host=$(envval SALVE_HOST); port=$(envval SALVE_PORT)
salve_url=http://${host:-127.0.0.1}:${port:-8766}/
key=$(envval SALVE_MODEL_KEY_FILE)
if [[ -n $key && ! -f $key ]]; then row "salve-server" failed "SALVE_MODEL_KEY_FILE $key (in $SALVE_ENV) does not exist"
elif up "$salve_url"; then row "salve-server" ok "$salve_url"
else row "salve-server" silent "$salve_url: devbox service 'salve', ./install.sh (systemd) or make run"; fi

echo
echo "== status ($( (( fix )) && echo setup || echo check only))"
bad=0 silent=0
for r in "${rows[@]}"; do
  IFS=$'\t' read -r name st note <<< "$r"
  printf '%-7s %-28s %s\n' "$st" "$name" "$note"
  case $st in ok | fixed | off) ;; silent) silent=$(( silent + 1 )) ;; *) bad=$(( bad + 1 )) ;; esac
done
(( silent == 0 )) || echo "$silent services gave no reply from here (not counted in the exit code)"
(( bad == 0 )) || { echo "$bad of ${#rows[@]} pieces need attention"; exit 1; }
echo "all pieces installed"
