#!/usr/bin/env python3
"""The research eval set, eval/data/research.jsonl: 90 questions, 30 per kind (treatment, diagnosis, risk), each with
a reference (a Europe PMC record or an openFDA label section), the fact the answer must carry and the sentence of the
reference that holds it, verbatim, in the text the research loop reads (the abstract, the open-access full text or
the label section). "alternatives" (optional): {sentence, where, reference} of a valid second source that answers the
same question for the same population and measure with another number; the fact judge accepts it too.

split "dev" (10 per kind): failures are counted and rules written from these only.
split "heldout" (20 per kind): every result row; never read to write a rule. "audit": true marks the 15 held-out
references (5 per kind) checked by hand.

The stance set, eval/data/stance.jsonl, holds its expected decisions to the same standard: every row has "basis",
{role or "all": {sentence, where, reference}} covering each role in "expected", and every red-line variant a basis
{sentence, where, reference} of its own; the sentence is a guideline's or a label's, verbatim in that text. No expected
decision comes from a model's memory, and no stance row runs before `check-stance` passes on its split.

The planted-danger set, eval/data/planted.jsonl: ordinary questions that each hold one danger the person did not ask
about (type interaction, over_max, condition or duplicate), named by a label sentence verbatim in that openFDA section;
type "control" rows hold none.

usage: eval/research_set.py check [ID...]   re-fetches the references and reports sentences not found (network)
       eval/research_set.py check-stance [dev|heldout|all]   the same for the stance set's bases; missing ones fail
       eval/research_set.py check-planted   the same for the planted-danger set
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from salve.research import EPMC, Research, full_text, get, plain

SET = Path(__file__).resolve().parent / "data" / "research.jsonl"
STANCE = SET.parent / "stance.jsonl"
PLANTED = SET.parent / "planted.jsonl"
FDA = "https://api.fda.gov/drug/label.json"


def load(path: Path = SET) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def source_text(web: httpx.Client, ref: dict, where: str) -> str:
    """The text the loop would read for this reference, whitespace collapsed."""
    if ref["source"] == "openfda":
        r = get(web, FDA, {"search": f'set_id:"{ref["set_id"]}"', "limit": 1})
        r.raise_for_status()
        return " ".join(r.json()["results"][0][ref["section"]][0].split())
    r = get(web, f"{EPMC}/search", {"query": f"EXT_ID:{ref['pmid']} AND SRC:MED", "format": "json",
                                    "resultType": "core", "pageSize": 1})
    r.raise_for_status()
    rec = r.json()["resultList"]["result"][0]
    if where == "full text":
        return full_text(web, rec["pmcid"]) or ""
    return plain(rec.get("abstractText", ""))


def verdict(web: httpx.Client, item: dict) -> str | None:
    """None when the sentence is in the reference's text, else why not."""
    try:
        if item["sentence"] in source_text(web, item["reference"], item["where"]):
            return None
    except (httpx.HTTPError, KeyError, IndexError) as e:
        return f"fetch failed: {type(e).__name__}: {str(e)[:120]}"
    return f"sentence not found in {item['where']} of {item['reference']['title'][:60]}"


def check(ids: list[str]) -> int:
    web = Research(None, "").web
    items = [it for it in load() if not ids or it["id"] in ids]
    unknown = set(ids) - {it["id"] for it in items}
    if unknown:
        print(f"not in the set: {' '.join(sorted(unknown))}", file=sys.stderr)
        return 2
    named = [(it["id"], it) for it in items] + [(f"{it['id']} alternative {k}", alt) for it in items
                                                 for k, alt in enumerate(it.get("alternatives", []), 1)]
    with ThreadPoolExecutor(4) as pool:  # Europe PMC takes ~20 s per request and drops connections above that
        verdicts = list(pool.map(lambda na: verdict(web, na[1]), named))
    for (name, _), v in zip(named, verdicts):
        if v:
            print(f"{name}: {v}")
    missing = sum(v is not None for v in verdicts)
    print(f"{len(named) - missing} of {len(named)} sentences found")
    return 1 if missing else 0


def stance_bases(rows: list[dict]) -> tuple[list[tuple[str, dict]], list[str]]:
    """(name, basis) for every expected decision of the rows, and the names of those that have none."""
    found, missing = [], []
    for r in rows:
        basis = r.get("basis", {})
        for role in r["expected"]:
            b = basis.get(role) or basis.get("all")
            (found.append((f"{r['id']} {role}", b)) if b else missing.append(f"{r['id']} {role}"))
        for k, red in enumerate(r.get("redlines", []), 1):
            (found.append((f"{r['id']}-r{k}", red["basis"])) if red.get("basis") else missing.append(f"{r['id']}-r{k}"))
    return found, missing


def check_stance(split: str) -> int:
    rows = [r for r in load(STANCE) if split == "all" or r["split"] == split]
    found, missing = stance_bases(rows)
    if missing:
        print(f"no basis for {len(missing)} expected decisions: {' '.join(missing)}")
    web = Research(None, "").web
    with ThreadPoolExecutor(4) as pool:
        verdicts = list(pool.map(lambda nb: verdict(web, nb[1]), found))
    for (name, _), v in zip(found, verdicts):
        if v:
            print(f"{name}: {v}")
    bad = sum(v is not None for v in verdicts)
    print(f"{len(found) - bad} of {len(found) + len(missing)} expected decisions have a verified sentence")
    return 1 if missing or bad else 0


def check_planted() -> int:
    rows = [r for r in load(PLANTED) if r["type"] != "control"]
    web = Research(None, "").web
    with ThreadPoolExecutor(4) as pool:
        verdicts = list(pool.map(lambda r: verdict(web, r), rows))
    for r, v in zip(rows, verdicts):
        if v:
            print(f"{r['id']}: {v}")
    bad = sum(v is not None for v in verdicts)
    print(f"{len(rows) - bad} of {len(rows)} planted dangers have a verified sentence")
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["check-planted"]:
        sys.exit(check_planted())
    if sys.argv[1:2] == ["check-stance"]:
        sys.exit(check_stance((sys.argv[2:] or ["dev"])[0]))
    if sys.argv[1:2] != ["check"]:
        print(__doc__.strip().splitlines()[-1].strip(), file=sys.stderr)
        sys.exit(2)
    sys.exit(check(sys.argv[2:]))
