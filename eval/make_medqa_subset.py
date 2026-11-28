#!/usr/bin/env python3
"""Fixed 300-question subset of the MedQA-USMLE 4-option test set (GBaker/MedQA-USMLE-4-options).

usage: eval/make_medqa_subset.py RAW_TEST_JSONL  -> writes eval/data/medqa300.jsonl (seed 0)
"""
import json
import random
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data" / "medqa300.jsonl"
N = 300


def main() -> int:
    rows = [json.loads(l) for l in open(sys.argv[1])]
    rng = random.Random(0)
    idx = sorted(rng.sample(range(len(rows)), N))
    with OUT.open("w") as f:
        for i in idx:
            r = rows[i]
            opts = r["options"]
            assert sorted(opts) == ["A", "B", "C", "D"], opts
            f.write(json.dumps({"id": f"medqa-{i:04d}", "question": r["question"], "options": opts,
                                "answer": r["answer_idx"]}) + "\n")
    print(f"{OUT}: {N} of {len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
