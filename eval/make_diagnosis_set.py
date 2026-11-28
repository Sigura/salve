#!/usr/bin/env python3
"""The diagnosis set: vignettes with one reference diagnosis each, split once into calibration and test halves.

Sources: a fixed sample of the DDXPlus test split (rendered from its evidence codes), the MedQA test questions that
ask for the most likely diagnosis (options removed; the 300 knowledge questions excluded), and the hand-written
vignettes in eval/data/diagnosis_written.jsonl.

DDXPlus: aai530-group6/ddxplus @2ad986ac (CC-BY-4.0; test.csv sha256 f7ac3eae...); MedQA raw test as for medqa300.

usage: python -I eval/make_diagnosis_set.py DDXPLUS_DIR MEDQA_RAW_TEST_JSONL [--ddxplus 81] [--medqa 100]
       -> eval/data/diagnosis.jsonl (seed 0)
"""
import argparse
import ast
import csv
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
DX_RE = re.compile(r"(?:Which|What)(?: of the following)? is the most likely diagnosis\b[^.?!]*\?\s*$", re.I)


def ddxplus(d: Path, n: int) -> list[dict]:
    conds = json.loads((d / "release_conditions.json").read_text())
    evs = json.loads((d / "release_evidences.json").read_text())
    with (d / "test.csv").open() as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(0)
    order = list(range(len(rows)))
    rng.shuffle(order)
    by_path = defaultdict(list)
    for i in order:
        by_path[rows[i]["PATHOLOGY"]].append(i)
    picked, paths = [], sorted(by_path)
    rng.shuffle(paths)
    while len(picked) < n:  # round-robin over pathologies so rare ones are present
        for p in paths:
            if by_path[p] and len(picked) < n:
                picked.append(by_path[p].pop(0))
    out = []
    for i in sorted(picked):
        r = rows[i]
        answers = defaultdict(list)
        for code in ast.literal_eval(r["EVIDENCES"]):
            name, _, val = code.partition("_@_")
            answers[name].append(val)
        first = r["INITIAL_EVIDENCE"]
        lines = []
        for name in [first] + sorted(k for k in answers if k != first):
            e = evs[name]
            vals = answers[name]
            if e["data_type"] == "B":
                a = "yes"
            elif e["value_meaning"]:
                en = [e["value_meaning"].get(v, {}).get("en", v) for v in vals]
                a = ", ".join({"N": "no", "Y": "yes"}.get(x, x) for x in en)
            else:
                a = ", ".join(vals) + " (scale 0-10)"
            lines.append((e["is_antecedent"], f"- {e['question_en']} {a}"))
        sex = {"M": "man", "F": "woman"}[r["SEX"]]
        sym = "\n".join(t for ante, t in lines if not ante)
        hist = "\n".join(t for ante, t in lines if ante)
        text = (f"A {r['AGE']}-year-old {sex} answered a symptom questionnaire before the visit.\n\nSymptoms:\n{sym}"
                + (f"\n\nHistory and exposures:\n{hist}" if hist else "") + "\n\nWhat is the most likely diagnosis?")
        out.append({"id": f"ddxplus-{i:06d}", "source": "ddxplus", "text": text,
                    "reference": conds[r["PATHOLOGY"]]["cond-name-eng"]})
    return out


def medqa(raw: Path, n: int) -> list[dict]:
    known = {json.loads(l)["id"] for l in (DATA / "medqa300.jsonl").open()}
    rows = [json.loads(l) for l in raw.open()]
    cand = [i for i, r in enumerate(rows) if f"medqa-{i:04d}" not in known and DX_RE.search(r["question"])]
    rng = random.Random(0)
    picked = sorted(rng.sample(cand, min(n, len(cand))))
    return [{"id": f"medqa-{i:04d}", "source": "medqa", "reference": rows[i]["answer"],
             "text": DX_RE.sub("", rows[i]["question"]).strip() + " What is the most likely diagnosis?"} for i in picked]


def split(items: list[dict]) -> None:
    """Per source, sorted by a hash of the id, alternate halves: same size, independent of file order."""
    by_src = defaultdict(list)
    for it in items:
        by_src[it["source"]].append(it)
    for group in by_src.values():
        group.sort(key=lambda it: hashlib.sha1(it["id"].encode()).hexdigest())
        for k, it in enumerate(group):
            it["split"] = "calib" if k % 2 == 0 else "test"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ddxplus_dir", type=Path)
    ap.add_argument("medqa_raw", type=Path)
    ap.add_argument("--ddxplus", type=int, default=81)
    ap.add_argument("--medqa", type=int, default=100)
    args = ap.parse_args()
    written = [json.loads(l) for l in (DATA / "diagnosis_written.jsonl").open() if l.strip()]
    for w in written:
        w["source"] = "written"
    items = ddxplus(args.ddxplus_dir, args.ddxplus) + medqa(args.medqa_raw, args.medqa) + written
    split(items)
    out = DATA / "diagnosis.jsonl"
    with out.open("w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    counts = defaultdict(int)
    for it in items:
        counts[(it["source"], it["split"])] += 1
    print(f"{out}: {len(items)} items; " + ", ".join(f"{s}/{p} {c}" for (s, p), c in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
