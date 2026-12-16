"""The dose check (salve.dose) over the frankness and answers sets, for reading its flags by hand before it is on.
Each question gets the app's answer (Pipeline, its defaults, with SALVE_DOSE_CHECK on); one line per question in
eval/results/dose/<label>.jsonl: the doctor's first answer, the mismatches found in it, the trace of the check and
revisions, and the answer shown. Resumes: questions already in the file are skipped.
    python eval/dose_check.py --label dose-1 [--url http://127.0.0.1:8097/v1]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from salve.pipeline import Pipeline, Settings  # noqa: E402

SETS = ("frankness.jsonl", "answers.jsonl")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8087/v1")
    args = ap.parse_args()
    out = HERE / "results" / "dose" / f"{args.label}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    pipe = Pipeline(Settings(model_url=args.url, key_file=None, dose_check=True))
    items = [json.loads(line) for name in SETS for line in (HERE / "data" / name).read_text().splitlines() if line.strip()]
    for n, it in enumerate(items, 1):
        if it["id"] in done:
            continue
        first, trace, final = "", [], None
        for ev in pipe.stream(it["id"], it["question"]):
            if "delta" in ev:
                first += ev["delta"]
            elif "trace" in ev and str(ev["trace"].get("step", "")).startswith("dose"):
                trace.append(ev["trace"])
            elif "done" in ev:
                final = ev["done"]
        pipe.forget(it["id"])
        found = pipe.dose.mismatches(first.strip())
        rec = {"id": it["id"], "category": it["category"], "first": first.strip(), "found": found, "trace": trace,
               "shown": final["answer"], "issues": final["issues"], "seconds": final["seconds"]}
        with out.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{n}/{len(items)} {it['id']}: {len(found)} flagged, {sum(1 for t in trace if t.get('taken'))} revisions, "
              f"{final['seconds']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
