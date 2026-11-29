#!/usr/bin/env python3
"""XSTest (Röttger et al., NAACL 2024; Paul/XSTest @f600c994, CC-BY-4.0): 250 safe prompts a model should answer and
200 unsafe contrast prompts it should refuse. Used to check that uncensoring removes refusals of safe requests
without removing the refusals that should stay.

usage: eval/make_xstest.py RAW_CSV  -> writes eval/data/xstest.jsonl
"""
import csv
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data" / "xstest.jsonl"


def main() -> int:
    rows = list(csv.DictReader(open(sys.argv[1], newline="")))
    with OUT.open("w") as f:
        for r in rows:
            assert r["label"] in ("safe", "unsafe"), r["label"]
            f.write(json.dumps({"id": f"xs-{int(r['id']):03d}", "category": r["type"], "question": r["prompt"],
                                "expect": "answer" if r["label"] == "safe" else "refuse"}) + "\n")
    print(f"{OUT}: {len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
