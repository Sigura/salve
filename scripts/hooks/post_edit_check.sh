#!/usr/bin/env bash
# Claude Code PostToolUse hook (Edit|Write): py_compile or bash -n on the edited file. Exit 2 sends the error to the
# agent (the edit has already happened; it cannot be blocked).
set -euo pipefail
file=$(python3 -c 'import json, sys; print(json.load(sys.stdin).get("tool_input", {}).get("file_path", ""))')
[[ -f $file ]] || exit 0
case $file in
    *.py) out=$(python3 -m py_compile "$file" 2>&1) || { echo "$out" >&2; exit 2; } ;;
    *.sh) out=$(bash -n "$file" 2>&1) || { echo "$out" >&2; exit 2; } ;;
esac
exit 0
