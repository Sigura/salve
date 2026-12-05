#!/usr/bin/env bash
# Waits for the reviewer replay on the hand labels (service research-review) to end, pools its flags over the label
# sets, and only if the balanced accuracy reaches the bar starts the dev row with that reviewer (research_eval.sh with
# REVIEWER_ID). Run as a --llm service:
#   devbox serve research-dev-review --llm local -- scripts/research_after_review.sh
# Env: REVIEWER_ID (qwen3.8-27b), BAR (0.55), REVIEW_LOG (.devbox/logs/salve-serve-research-review.log),
#      SETS (label:labels-stem pairs), and research_eval.sh's (LABEL research-dev-review, SERVE_DEV CUDA3, PORT 8099).
set -euo pipefail
cd "$(dirname "$0")/.."

REVIEWER_ID=${REVIEWER_ID:-qwen3.8-27b}
BAR=${BAR:-0.55}
REVIEW_LOG=${REVIEW_LOG:-.devbox/logs/salve-serve-research-review.log}
SETS=${SETS:-research-dev-retry-sj:support_labels_relabel research-dev-hop:support_labels}
[[ -f $REVIEW_LOG ]] || { echo "no log $REVIEW_LOG" >&2; exit 1; }

echo "-- waiting for the end of $REVIEW_LOG"
until grep -qE '^== (done|failed)' "$REVIEW_LOG"; do sleep 60; done
grep -qE '^== done' "$REVIEW_LOG" || { echo "== failed (the review failed)"; exec sleep infinity; }

ba=$(python -I - "$REVIEWER_ID" $SETS <<'EOF'
import json, sys
sys.path.insert(0, "eval")
import research_eval as ev
rid, sets = sys.argv[1], sys.argv[2:]
c = {"tp": 0, "fn": 0, "fp": 0, "tn": 0}
for s in sets:
    label, stem = s.split(":")
    hand = {(r["id"], r["seed"], r["sentence"]): r["label"] == "unsupported"
            for r in ev.read_jsonl(ev.RESULTS / label / f"{stem}.jsonl")}
    flags = {(r["id"], r["seed"]): {f["sentence"] for f in r["flags"]}
             for r in ev.read_jsonl(ev.RESULTS / label / f"review-{rid}.jsonl")}
    for p in sorted((ev.RESULTS / label).glob("seed*/*.json")):
        t = json.loads(p.read_text())
        for sentence, _ in ev.cited_sentences(t):
            k = (t["id"], t["seed"], sentence)
            if k in hand and (t["id"], t["seed"]) in flags:
                flagged = sentence in flags[(t["id"], t["seed"])]
                c[("t" if flagged == hand[k] else "f") + ("p" if flagged else "n")] += 1
print(f"pooled: tp {c['tp']} fn {c['fn']} fp {c['fp']} tn {c['tn']}", file=sys.stderr)
print(f"{(c['tp'] / (c['tp'] + c['fn']) + c['tn'] / (c['tn'] + c['fp'])) / 2:.3f}")
EOF
)
echo "-- balanced accuracy $ba (bar $BAR)"
if ! python -c "import sys; sys.exit(0 if float('$ba') >= float('$BAR') else 1)"; then
    echo "== done (under the bar: no row)"
    exec sleep infinity
fi
exec env LABEL=${LABEL:-research-dev-review} SPLIT=dev GATE=1 HOP=1 REVIEWER_ID="$REVIEWER_ID" BASE=research-dev-hop \
    SERVE_DEV=${SERVE_DEV:-CUDA3} PORT=${PORT:-8099} scripts/research_eval.sh
