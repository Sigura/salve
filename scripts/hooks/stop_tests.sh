#!/usr/bin/env bash
# Claude Code Stop hook: the tests of the Python files changed since the upstream branch (or HEAD) (the whole suite takes ~90 s), the raw pytest output
# sent back with exit 2 when they fail. At most MAX_BLOCKS blocks per session (a counter file reset when the tests
# pass); after that the stop goes through and the failure is reported to the user as a system message.
set -euo pipefail
MAX_BLOCKS=4
cd "${CLAUDE_PROJECT_DIR:-$(dirname "$0")/../..}"
session=$(python3 -c 'import json, sys; print(json.load(sys.stdin).get("session_id", "none"))')
count_file=${TMPDIR:-/tmp}/salve-stop-hook-$session
base=$(git rev-parse -q --verify "@{upstream}" || echo HEAD)  # unpushed commits and the working tree
changed=$( { git diff --name-only "$base"; git ls-files --others --exclude-standard; } | grep '\.py$' | sort -u || true)
tests=()
for f in $changed; do
    [[ -f $f ]] || continue
    if [[ $f == tests/test_*.py ]]; then
        tests+=("$f")
    else
        stem=$(basename "$f" .py)
        while IFS= read -r t; do tests+=("$t"); done < <(grep -lw "$stem" tests/test_*.py || true)
    fi
done
(( ${#tests[@]} )) || exit 0
mapfile -t tests < <(printf '%s\n' "${tests[@]}" | sort -u)
if out=$(PYTHONPATH="$PWD/src" python -m pytest -q "${tests[@]}" 2>&1); then
    rm -f "$count_file"
    exit 0
fi
n=$(( $(cat "$count_file" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "$count_file"
if (( n > MAX_BLOCKS )); then
    rm -f "$count_file"
    python3 -c 'import json, sys; print(json.dumps({"systemMessage": f"Stop hook: tests still fail after {sys.argv[1]} blocks; stop let through. Last output:\n" + sys.stdin.read()[-3000:]}))' "$MAX_BLOCKS" <<<"$out"
    exit 0
fi
printf 'Tests of the changed files fail (block %d of %d): python -m pytest -q %s\n%s\n' "$n" "$MAX_BLOCKS" "${tests[*]}" "$out" >&2
exit 2
