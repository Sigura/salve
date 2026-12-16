#!/usr/bin/env python3
"""Search-only replay of the kept sources on a label's stored pools (dev paper runs, no doctor): the pool is the top
100 of every stored query (`research_eval.py retrieval` writes retrieval.jsonl and hop.jsonl first) and the citation
hop's candidates; each source is embedded on title + abstract and ranked by its cosine to the question.

Arms, reference kept per run and per question against the first:
  doctor       the stored run's read sources (8 kept and the doctor's 2 hop picks), as the loop ran
  embed        the pool's 8 nearest to the question
  embed+picks  the 8 nearest and the stored run's 2 hop picks (as many reads as the loop)
  union +k     the stored run's reads and the k nearest not among them (k = 2, 4)
Hop candidates' abstracts are fetched from Europe PMC once, into abstracts.jsonl. Seconds: embedding one run's pool.

usage: pool_rank.py --label L --embed-url http://127.0.0.1:8089/v1 [--misses]"""
import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_eval as ev  # noqa: E402  (puts this checkout's src on the path)
from resume import append_jsonl, read_jsonl  # noqa: E402
from salve.library import Embedder, dot  # noqa: E402
from salve.research import MAX_SOURCES, merge, search  # noqa: E402

ABSTRACT_BATCH = 50
UNION_K = (2, 4)
# The embedder reads 2048 tokens per text (nomic-embed-text's training context, serve_embed.sh's slot); a longer
# abstract makes llama-server answer 500. 6000 characters stay under it with room for the task prefix.
EMBED_CHARS = 6000


def fetch_abstracts(web: httpx.Client, pmids: list[str], path: Path) -> dict[str, dict]:
    have = {r["pmid"]: r for r in read_jsonl(path, repair=True)}
    todo = [p for p in dict.fromkeys(pmids) if p not in have]
    print(f"{len(todo)} hop candidates without an abstract yet", flush=True)
    with path.open("a") as f:
        for i in range(0, len(todo), ABSTRACT_BATCH):
            batch = todo[i:i + ABSTRACT_BATCH]
            hits = {h["pmid"]: h for h in search(web, "SRC:MED AND EXT_ID:(" + " OR ".join(batch) + ")", size=100)}
            for p in batch:
                h = hits.get(p) or {}
                rec = {"pmid": p, "title": h.get("title", ""), "abstract": h.get("abstract", ""), "found": bool(h)}
                have[p] = rec
                append_jsonl(f, rec)
            if (i // ABSTRACT_BATCH) % 20 == 0:
                print(f"abstracts {i + len(batch)}/{len(todo)}", flush=True)
    return have


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--embed-url", required=True)
    ap.add_argument("--misses", action="store_true", help="list the embed arm's runs with the reference in the pool and not kept")
    args = ap.parse_args()
    folder = ev.RESULTS / args.label
    by_id = {it["id"]: it for it in ev.items("dev")}
    runs = {(r["id"], r["seed"]): r for r in read_jsonl(folder / "hop.jsonl")}
    if not runs:
        raise SystemExit(f"no {folder / 'hop.jsonl'}: run `research_eval.py retrieval --label {args.label}` first")
    cache = {(r["query"], r["sort"]): r["hits"] for r in read_jsonl(folder / "retrieval.jsonl")}
    titles = {}
    for r in read_jsonl(folder / "links.jsonl"):
        titles.update(r.get("titles") or {})
    traces = {(t["id"], t["seed"]): t for t in (json.loads(p.read_text()) for p in sorted(folder.glob("seed*/*.json")))
              if (t["id"], t["seed"]) in runs}
    year = date.today().year
    web = httpx.Client(timeout=90)
    abstracts = fetch_abstracts(web, [p for r in runs.values() for p in r["hop"]], folder / "abstracts.jsonl")
    embed = Embedder(args.embed_url.rstrip("/"))

    found: dict[str, dict[str, int]] = {}
    pool_found: dict[str, int] = {}
    seconds, misses = [], []
    for key, t in sorted(traces.items()):
        qid, item = key[0], by_id[key[0]]
        pmid = item["reference"]["pmid"]
        plan = [q for q in next(e["plan"] for e in t["events"] if "plan" in e) if q["kind"] != "label"]
        stored = next(e["hits"] for e in t["events"] if "hits" in e)
        labels = [h for h in stored if h.get("source") == "openfda"]
        picks = next((e["hop"].get("added") or [] for e in t["events"] if "hop" in e), [])
        results = [cache[(ev.query_string(f"TITLE_ABS:({q['terms']})" if q.get("sort") == "CITED desc" else q["terms"], q["kind"], year),
                          q.get("sort"))] for q in plan]
        pool = merge(results, limit=10**6)
        have = {h["pmid"] for h in pool if h.get("pmid")}
        pool += [{"pmid": p, "title": abstracts[p]["title"] or titles.get(p, [""])[0], "abstract": abstracts[p]["abstract"]}
                 for p in runs[key]["hop"] if p not in have]
        texts = [f"{h['title']}. {h['abstract']}".strip()[:EMBED_CHARS] for h in pool]
        t0 = time.monotonic()
        vq = embed([item["question"]], "query")[0]
        vd = embed(texts, "document")
        seconds.append(time.monotonic() - t0)
        ranked = [h for _, h in sorted(zip((dot(vq, v) for v in vd), pool), key=lambda x: -x[0])]
        top = [h.get("pmid") for h in ranked[:MAX_SOURCES - len(labels)]]
        arms = {"doctor (stored run: 8 kept + 2 picks)": ev.reference_found(item, t),
                "loop today (8 kept) + stored picks": runs[key]["loop_found"] or pmid in picks,
                f"embed: {MAX_SOURCES} nearest": pmid in top,
                f"embed+picks: {MAX_SOURCES} nearest + stored picks": pmid in top or pmid in picks}
        read = {h.get("pmid") for h in stored if h.get("pmid")}
        extra = [h.get("pmid") for h in ranked if h.get("pmid") not in read]
        for k in UNION_K:
            arms[f"union +{k}: stored reads + {k} nearest not among them"] = ev.reference_found(item, t) or pmid in extra[:k]
        for name, hit in arms.items():
            per_q = found.setdefault(name, {})
            per_q[qid] = per_q.get(qid, 0) + bool(hit)
        in_pool = any(h.get("pmid") == pmid for h in pool)
        pool_found[qid] = pool_found.get(qid, 0) + in_pool
        if args.misses and in_pool and pmid not in top:
            rank = next(i for i, h in enumerate(ranked) if h.get("pmid") == pmid) + 1
            misses.append(f"{qid} seed {key[1]}: reference rank {rank} of {len(pool)}; kept: "
                          + " | ".join(h["title"][:70] for h in ranked[:3]))
    base = found["doctor (stored run: 8 kept + 2 picks)"]
    n = len(traces)
    print(f"\n{args.label}: {n} dev paper runs on {len(base)} questions; reference in the pool {sum(pool_found.values())}/{n} "
          f"runs; embedding s a run: median {sorted(seconds)[len(seconds) // 2]:.1f}, max {max(seconds):.1f}\n")
    print("| arm | runs with the reference | questions | gained | lost |\n|---|---|---|---|---|")
    for name, per_q in found.items():
        gained = sorted(q for q in per_q if per_q[q] > base[q])
        lost = sorted(q for q in per_q if per_q[q] < base[q])
        print(f"| {name} | {sum(per_q.values())}/{n} | {sum(v > 0 for v in per_q.values())}/{len(per_q)} | "
              f"{len(gained)} {' '.join(gained)} | {len(lost)} {' '.join(lost)} |")
    if misses:
        print("\nin the pool, not among the 8 nearest:\n  " + "\n  ".join(misses))
    return 0


if __name__ == "__main__":
    sys.exit(main())
