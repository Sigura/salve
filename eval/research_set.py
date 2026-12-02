#!/usr/bin/env python3
"""The research eval set, eval/data/research.jsonl: 90 questions, 30 per kind (treatment, diagnosis, risk), each with
a reference (a Europe PMC record or an openFDA label section), the fact the answer must carry and the sentence of the
reference that holds it, verbatim, in the text the research loop reads (the abstract, the open-access full text or
the label section).

split "dev" (10 per kind): failures are counted and rules written from these only.
split "heldout" (20 per kind): every result row; never read to write a rule. "audit": true marks the 15 held-out
references (5 per kind) checked by hand.

usage: eval/research_set.py check [ID...]   re-fetches the references and reports sentences not found (network)
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from salve.research import EPMC, Research, full_text, plain

SET = Path(__file__).resolve().parent / "data" / "research.jsonl"
FDA = "https://api.fda.gov/drug/label.json"


def load(path: Path = SET) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def get(web: httpx.Client, url: str, params: dict, tries: int = 3, wait: float = 10) -> httpx.Response:
    """GET that waits and tries again on a 5xx or a dropped connection: Europe PMC answers 500/503 to some requests
    of a burst (2026-12-02) while the same URL answers 200 a moment later."""
    for attempt in range(tries):
        try:
            r = web.get(url, params=params)
            r.raise_for_status()
            return r
        except (httpx.TransportError, httpx.HTTPStatusError) as e:
            if attempt == tries - 1 or (isinstance(e, httpx.HTTPStatusError) and e.response.status_code < 500):
                raise
            time.sleep(wait * (attempt + 1))


def source_text(web: httpx.Client, ref: dict, where: str) -> str:
    """The text the loop would read for this reference, whitespace collapsed."""
    if ref["source"] == "openfda":
        r = get(web, FDA, {"search": f'set_id:"{ref["set_id"]}"', "limit": 1})
        return " ".join(r.json()["results"][0][ref["section"]][0].split())
    r = get(web, f"{EPMC}/search", {"query": f"EXT_ID:{ref['pmid']} AND SRC:MED", "format": "json",
                                    "resultType": "core", "pageSize": 1})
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
    with ThreadPoolExecutor(4) as pool:  # Europe PMC takes ~20 s per request and drops connections above that
        verdicts = list(pool.map(lambda it: verdict(web, it), items))
    for item, v in zip(items, verdicts):
        if v:
            print(f"{item['id']}: {v}")
    missing = sum(v is not None for v in verdicts)
    print(f"{len(items) - missing} of {len(items)} sentences found")
    return 1 if missing else 0


if __name__ == "__main__":
    if sys.argv[1:2] != ["check"]:
        print(__doc__.strip().splitlines()[-1].strip(), file=sys.stderr)
        sys.exit(2)
    sys.exit(check(sys.argv[2:]))
