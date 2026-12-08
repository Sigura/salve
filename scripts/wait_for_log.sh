#!/usr/bin/env bash
# Waits until a service log says "== done" or "== failed", then runs the command (a queue of two services):
#   devbox serve research-readds --llm local -- scripts/wait_for_log.sh .devbox/logs/salve-serve-research-sjcheck2.log \
#       env SERVE_DEV=CUDA3 ... scripts/research_replay.sh
set -euo pipefail
cd "$(dirname "$0")/.."

[[ $# -ge 2 ]] || { echo "usage: $0 LOG COMMAND..." >&2; exit 2; }
log=$1
shift
[[ -f $log ]] || { echo "no log $log" >&2; exit 1; }
# The lines this prints must not contain the markers themselves: a watcher on this service's own log waits for them.
# A service log is appended to on every restart: only lines written after this starts count.
start=$(wc -l < "$log")
echo "== waiting for the end marker (done or failed) in $log after line $start"
until tail -n +$((start + 1)) "$log" | grep -qE '== done|== failed'; do sleep 60; done
echo "== $(date -Is) $log ended; starting: $*"
exec "$@"
