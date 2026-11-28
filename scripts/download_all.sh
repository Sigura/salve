#!/usr/bin/env bash
# Fetch every file in scripts/downloads.txt, N at a time, resumable: rerun after any failure or reboot and it
# continues the .part files and skips verified ones. Logs: work/dl/<repo>__<file>.log, summary on stdout.
# usage: scripts/download_all.sh [-j N]      (default 3 parallel; detach with: setsid nohup scripts/download_all.sh &)
set -euo pipefail
cd "$(dirname "$0")/.."
jobs=3
[[ ${1:-} == -j ]] && jobs=$2
for t in curl python; do command -v $t >/dev/null || { echo "missing $t" >&2; exit 1; }; done
[[ -f docs/hf-pins.json ]] || { echo "no docs/hf-pins.json" >&2; exit 1; }
mkdir -p work/dl
one() {
  local repo=$1 file=$2 log="work/dl/${1//\//__}__${2//\//_}.log"
  if [[ $file == ALL ]]; then
    file=$(python -I -c 'import json,sys; print(" ".join(json.load(open("docs/hf-pins.json"))[sys.argv[1]]["files"]))' "$repo")
  fi
  # shellcheck disable=SC2086
  if python -I scripts/download.py "$repo" $file > "$log" 2>&1; then echo "done  $repo $2"; else echo "FAILED $repo $2 (see $log)"; fi
}
export -f one
echo "== $(date +%H:%M) downloading with $jobs workers"
grep -vE '^\s*(#|$)' scripts/downloads.txt | xargs -P "$jobs" -L 1 bash -c 'one "$0" "$1"'
echo "== $(date +%H:%M) finished; verified files: models/versions.tsv"
