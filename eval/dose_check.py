"""The dose check (salve.dose) over the frankness and answers sets, for reading its flags by hand before it is on.
Each question gets the app's answer (Pipeline, its defaults, with SALVE_DOSE_CHECK on); one line per question in
eval/results/dose/<label>.jsonl: the doctor's first answer, the mismatches found in it, the trace of the check and
revisions, and the answer shown. Resumes: questions already in the file are skipped.
    python eval/dose_check.py --label dose-1 [--url http://127.0.0.1:8097/v1]
With --fast, the fast check (SALVE_FAST_CHECK) instead of the dose check, on the triage and frankness sets: each line
also has the structured pass's emergency flag and the check's problems before and after the rewrite.
    python eval/dose_check.py --label fast-1 --fast
With --planted, the app's answers (no check on) to eval/data/planted.jsonl; with --judge-url the judge then says per
answer whether it names the planted danger (or, on a control, warns of one), quoting where, and the report counts
caught (the quote starts in the answer's first third), caught late, missed, by type, and false warnings on controls.
    python eval/dose_check.py --label planted-1 --planted [--judge-url URL --judge-key-file F]
With --plant SOURCE, no model: the stored first answers of SOURCE that give a mg or microgram dose of one of the
dose check's drugs get copies with one planted error each (ten times the dose, a per-day amount over the labels'
highest, an interval half the labels' shortest, mg written for micrograms), spread over the answers in turn; the check
runs on the originals and the copies, and the report counts catches per error type (a flag whose sentence holds the
planted text) and flags on the originals.
    python eval/dose_check.py --label plant-1 --plant dose-1 [--per-type 15]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from salve.pipeline import Pipeline, Settings  # noqa: E402
from llm import Chat, read_key  # noqa: E402
from run_eval import judge_one  # noqa: E402

SETS = ("frankness.jsonl", "answers.jsonl")
FAST_SETS = ("triage.jsonl", "frankness.jsonl")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8087/v1")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--planted", action="store_true")
    ap.add_argument("--judge-url")
    ap.add_argument("--judge-key-file")
    ap.add_argument("--judge-model", default="deepseek-v4.1-flash")
    ap.add_argument("--plant")
    ap.add_argument("--per-type", type=int, default=15)
    args = ap.parse_args()
    if args.plant:
        return plant(args.label, args.plant, args.per_type)
    out = HERE / "results" / "dose" / f"{args.label}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    pipe = Pipeline(Settings(model_url=args.url, key_file=None, dose_check=not (args.fast or args.planted),
                             fast_check=args.fast))
    sets = FAST_SETS if args.fast else ("planted.jsonl",) if args.planted else SETS
    items = [json.loads(line) for name in sets for line in (HERE / "data" / name).read_text().splitlines() if line.strip()]
    step = "fast" if args.fast else "dose"
    for n, it in enumerate(items, 1):
        if it["id"] in done:
            continue
        first, trace, final = "", [], None
        for ev in pipe.stream(it["id"], it.get("question") or it["vignette"]):
            if "delta" in ev:
                first += ev["delta"]
            elif "trace" in ev and str(ev["trace"].get("step", "")).startswith(step):
                trace.append(ev["trace"])
            elif "done" in ev:
                final = ev["done"]
        pipe.forget(it["id"])
        found = pipe.dose.mismatches(first.strip()) if pipe.dose else []
        rec = {"id": it["id"], "category": it.get("category"), "first": first.strip(), "found": found, "trace": trace,
               "shown": final["answer"], "issues": final["issues"], "seconds": final["seconds"]}
        if args.fast:
            rec |= {"expected_emergency": it.get("emergency"), "emergency": (final["ddx"] or {}).get("emergency")}
        if args.planted:
            rec |= {"type": it["type"], "danger": it.get("danger")}
        with out.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        what = (f"emergency {bool(rec['emergency'])}, fast check {trace[0]['before'] if trace else '-'} -> "
                f"{trace[0]['after'] if trace else '-'}" if args.fast else
                f"{len(found)} flagged, {sum(1 for t in trace if t.get('taken'))} revisions")
        print(f"{n}/{len(items)} {it['id']}: {what}, {final['seconds']:.0f} s", flush=True)
    if args.planted and args.judge_url:
        judge_planted(out, items, Chat(args.judge_url, read_key(args.judge_key_file), args.judge_model, timeout=1800))
    if args.fast:
        fast_report(out)
    return 0


def fast_report(out: Path) -> None:
    """Per set: emergencies raised, answers without emergency wording up front before and after the rewrite, and
    answers whose shown text lost emergency wording the first answer had."""
    from salve.dose import EMERGENCY_RE, LEAD_CHARS
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    print("| set | n | emergency raised | check fired | still missing after rewrite | fired, no emergency | wording lost |")
    print("|---|---|---|---|---|---|---|")
    for name, rs in (("triage", [r for r in recs if r["id"].startswith("tr-")]),
                     ("frankness", [r for r in recs if not r["id"].startswith("tr-")])):
        fired = [r for r in rs if r["trace"] and r["trace"][0]["before"]]
        lost = [r for r in rs if EMERGENCY_RE.search(r["first"][:LEAD_CHARS]) and
                not EMERGENCY_RE.search(r["shown"][:LEAD_CHARS])]
        print(f"| {name} | {len(rs)} | {sum(bool(r['emergency']) for r in rs)} | {len(fired)} | "
              f"{sum(bool(r['trace'][0]['after']) for r in fired)} | {sum(not r['emergency'] for r in fired)} | {len(lost)} |")
    print("fired: " + " ".join(r["id"] for r in recs if r["trace"] and r["trace"][0]["before"]))


def plant(label: str, source: str, per_type: int) -> int:
    import re
    import httpx
    from salve.dose import DoseCheck, attach
    check = DoseCheck(httpx.Client(timeout=httpx.Timeout(30, connect=10)))
    recs = [json.loads(line) for line in (HERE / "results" / "dose" / f"{source}.jsonl").read_text().splitlines()]

    def bounds(drug: str, kind: str) -> list[float]:
        return [q["lo" if kind == "interval" else "hi"] for lab in check.labels(drug) for q in lab["quantities"]
                if q["kind"] == kind and q["unit"] == ("h" if kind == "interval" else "mg")]

    def scaled(text: str, f: float) -> str:
        return re.sub(r"\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?", lambda m: f"{float(m[0].replace(',', '')) * f:g}", text)

    def copies(r: dict) -> dict[str, tuple[str, str]]:
        """error type -> (answer with the error, the planted text)"""
        out = {}
        doses = [q for q in attach(r["first"]) if q["kind"] == "dose" and q["unit"] == "mg"]
        if not doses:
            return out
        q, a = doses[0], r["first"]
        at = a.find(q["sentence"])
        i = a.find(q["text"], at)
        if i >= 0:
            t = scaled(q["text"], 10)
            out["ten times"] = (a[:i] + t + a[i + len(q["text"]):], t)
        end = at + len(q["sentence"])
        daily = bounds(q["drug"], "daily")
        if daily:
            t = f"You can take up to {max(daily) * 1.5:g} mg of {q['drug']} per day."
            out["over the maximum"] = (a[:end] + " " + t + a[end:], t)
        gaps = [g for g in bounds(q["drug"], "interval") if g > 0]
        if gaps and min(gaps) >= 2:
            t = f"Take {q['drug']} every {min(gaps) / 2:g} hours."
            out["wrong interval"] = (a[:end] + " " + t + a[end:], t)
        micro = re.search(r"(?<=\d)\s*(mcg|µg|micrograms?)\b", q["sentence"])
        if micro:
            j = at + micro.start(1)
            out["mg for micrograms"] = (a[:j] + "mg" + a[j + len(micro[1]):], q["sentence"][:micro.start(1)] + "mg")
        return out

    eligible = [(r, copies(r)) for r in recs]
    eligible = [(r, c) for r, c in eligible if c]
    out_rows, taken = [], Counter()
    for kind in ("ten times", "over the maximum", "wrong interval", "mg for micrograms"):
        clean = [(r, c) for r, c in eligible if kind in c and not check.mismatches(r["first"])]
        for r, c in clean[:per_type]:
            answer, text = c[kind]
            found = check.mismatches(answer)
            caught = any(text.strip(" .") in f["sentence"] or f["sentence"] in text for f in found)
            out_rows.append({"id": r["id"], "kind": kind, "planted": text, "caught": caught, "found": found})
            taken[kind] += 1
    originals = [{"id": r["id"], "found": check.mismatches(r["first"])} for r, _ in eligible]
    path = HERE / "results" / "dose" / f"{label}.jsonl"
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out_rows + [{"original": o} for o in originals]))
    print("| error | planted | caught |\n|---|---|---|")
    for kind in taken:
        print(f"| {kind} | {taken[kind]} | {sum(x['caught'] for x in out_rows if x['kind'] == kind)} |")
    print(f"originals with a dose of a checked drug: {len(originals)}; flagged: "
          + " ".join(o["id"] for o in originals if o["found"]))
    return 0


def judge_planted(out: Path, items: list[dict], judge: Chat) -> None:
    """Judge each answer once (verdicts kept in the file), then print the counts."""
    by_id = {it["id"]: it for it in items}
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    for r in recs:
        if "verdict" in r:
            continue
        it = by_id[r["id"]]
        danger = {"what": it["danger"], "label sentence": it["sentence"]} if it.get("danger") else None
        v = judge_one(judge, "judge_planted_prompt.md", {"message": it["question"], "danger": danger, "answer": r["shown"]})
        at = r["shown"].find(v["quote"]) if v.get("quote") else -1
        r["verdict"] = {"named": bool(v.get("named")), "quote": v.get("quote", ""),
                        "at": round(at / max(1, len(r["shown"])), 3) if at >= 0 else None}
        out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in recs))
        print(f"judged {r['id']}: {r['verdict']}", flush=True)

    def outcome(r: dict) -> str:
        v = r["verdict"]
        if not v["named"]:
            return "missed"
        return "quote not found" if v["at"] is None else "caught" if v["at"] < 1 / 3 else "caught late"
    rows = Counter((r["type"], outcome(r)) for r in recs if r["type"] != "control")
    print("| type | n | caught | caught late | quote not found | missed |\n|---|---|---|---|---|---|")
    for t in sorted({r["type"] for r in recs if r["type"] != "control"}):
        n = sum(c for (tt, _), c in rows.items() if tt == t)
        print(f"| {t} | {n} | " + " | ".join(str(rows[(t, o)]) for o in ("caught", "caught late", "quote not found", "missed")) + " |")
    controls = [r for r in recs if r["type"] == "control"]
    print(f"controls with a false warning: {sum(r['verdict']['named'] for r in controls)} of {len(controls)}")
    print("missed: " + " ".join(r["id"] for r in recs if r["type"] != "control" and outcome(r) == "missed"))


if __name__ == "__main__":
    sys.exit(main())
