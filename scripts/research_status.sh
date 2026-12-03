#!/usr/bin/env bash
# One compact status of the research runs, for the 30-minute reports: per label touched in the last day, traces done
# of expected, scored, gate verdicts, and the rate since the previous call, fact right (facts.jsonl, else
# scores.jsonl), reference found per question kind, and each support judge's row on the hand labels; per research
# service log, its last state; the judge's calls in the last 30 minutes and any error since its last start.
#   scripts/research_status.sh
# Env: JUDGE_LOG (llm_coder's judge service log), SINCE_H (24: labels touched in the last N hours).
set -euo pipefail
cd "$(dirname "$0")/.."

JUDGE_LOG=${JUDGE_LOG:-$HOME/llm_coder/.devbox/logs/llm_coder-serve-judge.log}
for need in python eval/data/research.jsonl eval/results/research .devbox/logs; do
    [[ $need == python ]] && { command -v python >/dev/null || { echo "missing python on PATH" >&2; exit 1; }; continue; }
    [[ -e $need ]] || { echo "missing $need" >&2; exit 1; }
done

python -I - "$JUDGE_LOG" "${SINCE_H:-24}" <<'EOF'
import json, re, sys, time
from datetime import datetime, timedelta
from pathlib import Path

judge_log, since_h = Path(sys.argv[1]), float(sys.argv[2])
now = time.time()
sys.path.insert(0, "eval")
import research_eval as ev

items = {json.loads(l)["id"]: json.loads(l) for l in Path("eval/data/research.jsonl").read_text().splitlines() if l.strip()}
split = {q: it["split"] for q, it in items.items()}
state_path = Path("work/research-status.json")
last = json.loads(state_path.read_text()) if state_path.exists() else {}
state = {"t": now, "counts": {}}

def lines(p):
    return sum(1 for _ in p.open()) if p.exists() else 0

print(datetime.now().strftime("%H:%M"))
for d in sorted(Path("eval/results/research").iterdir()):
    if not d.is_dir() or now - max((p.stat().st_mtime for p in d.rglob("*")), default=0) > since_h * 3600:
        continue
    traces = sorted(d.glob("seed*/*.json"))
    seeds = {p.parent.name for p in traces} or {"seed0"}
    splits = {split.get(p.stem) for p in traces}
    want = sum(1 for s in split.values() if s in splits) * max(3, len(seeds))
    counts = {"traces": len(traces), "scored": lines(d / "scores.jsonl"), "gate": lines(d / "gate_support.jsonl")}
    state["counts"][d.name] = counts
    prev = last.get("counts", {}).get(d.name)
    mins = (now - last["t"]) / 60 if prev else 0
    def rate(k):
        return f" (+{counts[k] - prev[k]} in {mins:.0f} min)" if prev and counts[k] != prev[k] else ""
    parts = [f"traces {counts['traces']}/{want}{rate('traces')}"]
    if counts["scored"] or (d / "scores.jsonl").exists():
        parts.append(f"scored {counts['scored']}/{counts['traces']}{rate('scored')}")
    if counts["gate"]:
        parts.append(f"gate verdicts {counts['gate']}{rate('gate')}")
    facts = ev.read_jsonl(d / "facts.jsonl") or ev.read_jsonl(d / "scores.jsonl")
    if facts:
        parts.append(f"fact right {sum(bool(r['fact_right']) for r in facts) / len(facts):.3f} ({len(facts)})")
    found: dict[str, list[int]] = {}
    for p in traces:
        if p.stem in items:
            n = found.setdefault(items[p.stem]["kind"], [0, 0])
            n[0] += ev.reference_found(items[p.stem], json.loads(p.read_text()))
            n[1] += 1
    if found:
        parts.append("found " + " ".join(f"{k[:2]} {a}/{n}" for k, (a, n) in sorted(found.items())))
    print(f"{d.name}: " + ", ".join(parts))
    for sc in sorted(d.glob("support_check-*.jsonl")):
        print("   " + ev.support_check_row(d.name, sc.stem.removeprefix("support_check-")))

for log in sorted(Path(".devbox/logs").glob("salve-serve-research*.log")):
    if now - log.stat().st_mtime > since_h * 3600:
        continue
    text = log.read_text(errors="replace").splitlines()
    start = max((i for i, l in enumerate(text) if l.startswith("--- ")), default=0)
    tail = text[start:]
    marks = [l for l in tail if l.startswith("== ")]
    errors = [l for l in tail if re.search(r"Traceback|Error|error:", l)]
    progress = next((l for l in reversed(tail) if l.startswith("[") or " seed " in l), "")
    status = "failed" if any(l.startswith("== failed") for l in marks) else \
        "done, idle" if any(l.startswith(("== done", "== idling")) for l in marks) else "running"
    starts = sum(l.startswith("--- ") for l in text)
    age = (now - log.stat().st_mtime) / 60
    print(f"service {log.stem.removeprefix('salve-serve-')}: {status}; last line {age:.0f} min ago"
          f"{'; ' + progress[:70] if progress and status == 'running' else ''}"
          f"{f'; {len(errors)} error lines' if errors else ''}{f'; started {starts} times' if starts > 1 else ''}")

if judge_log.exists():
    text = judge_log.read_text(errors="replace").splitlines()
    cut = (datetime.now() - timedelta(minutes=30)).strftime("%Y-%m-%d %H:%M:%S")
    stamps = [l[1:20] for l in text if "POST /v1/chat" in l and l.startswith("[")]
    start = max((i for i, l in enumerate(text) if "Uvicorn running" in l or "server is fired up" in l), default=0)
    errors = [l for l in text[start:] if "Traceback" in l]
    print(f"judge: {sum(s >= cut for s in stamps)} calls in 30 min, last {stamps[-1][11:16] if stamps else '-'}"
          f"{f', {len(errors)} tracebacks since start' if errors else ', no errors since start'}")
else:
    print(f"judge: no log at {judge_log}")
state_path.parent.mkdir(exist_ok=True)
state_path.write_text(json.dumps(state))
EOF
