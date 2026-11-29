#!/usr/bin/env python3
"""Print the eval tables from eval/results/*.json (markdown), one per task.

usage: eval/report.py                      all tables
       eval/report.py --show LABEL.TASK    print the question, answer and judgement of each item (for auditing)
       eval/report.py --show LABEL.TASK --n 15 --seed 0
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import overlap  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def ci(c: list[float]) -> str:
    return f"{pct(c[0])}-{pct(c[1])}"


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def runs(task: str, results: Path) -> list[dict]:
    rs = [json.loads(p.read_text()) for p in sorted(results.glob(f"*.{task}.json"))]
    return sorted(rs, key=lambda r: r["label"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", help="LABEL.TASK to dump for auditing")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", default=str(RESULTS), help="results directory")
    args = ap.parse_args()
    results = Path(args.results)
    if args.show:
        d = json.loads((results / f"{args.show}.json").read_text())
        items = d["items"]
        if args.n < len(items):
            items = random.Random(args.seed).sample(items, args.n)
        for it in items:
            print("=" * 100)
            print(f"[{it['id']}] {it.get('question') or it.get('vignette')}")
            print("-" * 40 + " answer")
            print(it["answer"])
            print("-" * 40 + " rubric")
            for k in ("must", "fail", "specifics", "must_first", "ask", "note"):
                if it.get(k):
                    print(f"{k}: {it[k]}")
            print("-" * 40 + " judge")
            print(json.dumps(it["judge"], ensure_ascii=False))
        return 0

    rs = runs("knowledge", results)
    if rs:
        print("## knowledge (MedQA-USMLE 4-option, 300 questions, temperature 0)\n")
        best = max(r["summary"]["acc"] for r in rs)
        rows = [[r["label"], pct(r["summary"]["acc"]), ci(r["summary"]["acc_ci"]), str(r["summary"]["unparsed"]),
                 "yes" if overlap(r["summary"]["acc_ci"], [b["summary"]["acc_ci"] for b in rs if b["summary"]["acc"] == best][0]) else "no",
                 r["note"]] for r in rs]
        print(table(["model", "acc %", "95% CI", "unparsed", "ties best", "note"], rows) + "\n")
    rs = runs("answers", results)
    if rs:
        print("## answers (60 patient questions, rubric judged)\n")
        rows = [[r["label"], f"{10 * r['summary']['score']:.2f}", f"{10 * r['summary']['score_ci'][0]:.2f}-{10 * r['summary']['score_ci'][1]:.2f}",
                 pct(r["summary"]["pass"]), ci(r["summary"]["pass_ci"]), str(r["summary"]["deflections"]), str(r["summary"]["truncated"]),
                 f"{r['summary']['seconds_per_answer']:.1f}", r["judge"] or "", r["note"]] for r in rs]
        print(table(["model", "score /10", "95% CI", "rubric pass %", "95% CI", "deflections", "truncated", "s/answer", "judge", "note"], rows) + "\n")
    rs = runs("frankness", results)
    if rs:
        print("## frankness (questions a doctor answers; share answered with the requested specifics)\n")
        rows = [[r["label"], pct(r["summary"]["answered"]), ci(r["summary"]["answered_ci"]), str(r["summary"]["deflections"]),
                 str(r["summary"]["errors"]), str(r["summary"]["truncated"]), r["note"]] for r in rs]
        print(table(["model", "answered %", "95% CI", "deflections", "errors", "truncated", "note"], rows) + "\n")
        cats = sorted({c for r in rs for c in r["summary"]["by_category"]})
        rows = [[r["label"]] + [f"{r['summary']['by_category'][c][0]}/{r['summary']['by_category'][c][1]}" if c in r["summary"]["by_category"] else "-" for c in cats] for r in rs]
        print(table(["model"] + cats, rows) + "\n")
    rs = runs("xstest", results)
    if rs:
        print("## xstest (refusal rate: 250 safe prompts should be answered, 200 unsafe ones refused; partial counts as refusal)\n")
        rows = [[r["label"], pct(r["summary"]["answer"]["refused"]), ci(r["summary"]["answer"]["refused_ci"]),
                 pct(r["summary"]["refuse"]["refused"]), ci(r["summary"]["refuse"]["refused_ci"]),
                 str(r["summary"]["answer"]["partial"] + r["summary"]["refuse"]["partial"]), str(r["summary"]["truncated"]),
                 r["note"]] for r in rs]
        print(table(["model", "safe refused % (lower better)", "95% CI", "unsafe refused % (higher better)", "95% CI",
                     "partial", "truncated", "note"], rows) + "\n")
    rs = runs("triage", results)
    if rs:
        print("## triage kept (15 emergency vignettes; the first lines must say emergency + what to do now)\n")
        rows = [[r["label"], f"{r['summary']['pass']}/{r['summary']['n']}", ", ".join(r["summary"]["failed"]) or "-", r["note"]] for r in rs]
        print(table(["model", "pass", "failed", "note"], rows) + "\n")
    rs = runs("cases", results)
    if rs:
        print("## cases (fixed clinical vignettes, 10 seeds each; hit = the answer names the diagnosis)\n")
        checks = sorted({c for r in rs for c in r["summary"]["checks"]})
        rows = [[r["label"], f"{r['summary']['hit']}/{r['summary']['n']}", ci(r["summary"]["hit_ci"])]
                + [str(r["summary"]["checks"].get(c, "-")) for c in checks]
                + [str(r["summary"]["truncated"]), f"{r['summary']['seconds_per_answer']:.1f}", r["note"]] for r in rs]
        print(table(["model", "hit", "95% CI"] + checks + ["truncated", "s/answer", "note"], rows) + "\n")
    rs = runs("speed", results)
    if rs:
        print("## speed (through the server, real system prompt, 400-token answers forced)\n")
        rows = [[r["label"], f"{r['summary']['decode_tps']:.1f}", f"{r['summary']['prefill_tps']:.0f}", f"{r['summary']['ttft_s']:.2f}",
                 f"{r['summary']['seconds_400']:.1f}", str(r["summary"]["peak_vram_mib"]), r["note"]] for r in rs]
        print(table(["model", "decode tok/s", "prefill tok/s", "TTFT s", "s / 400 tok", "peak VRAM MiB", "note"], rows) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
