#!/usr/bin/env python3
"""Diagnosis-set eval of the confidence methods (src/salve/ddx.py).

run     per model: for every case of eval/data/diagnosis.jsonl, one greedy structured pass and N sampled ones, the
        merge of the sampled names, the match of every name to the reference, and the scoring pass over the greedy
        pass's candidates. One line per case in eval/results/ddx/LABEL.jsonl; reruns skip finished cases.
report  rows on the test half (temperatures fitted on the calibration half): single, repeats N=3/5/10, surest try
        (stated confidence, mean token probability), scoring raw and calibrated.
merges  50 merge verdicts drawn at random from a merge cache, for the hand check.

usage: python -I eval/ddx_eval.py run --label L --url http://127.0.0.1:8087/v1 [--n 10] [--sampling JSON]
           [--workers 1] [--merge-url URL --merge-label ML] [--limit N] [--split all|calib|test]
       python -I eval/ddx_eval.py report LABEL... [--json]
       python -I eval/ddx_eval.py merges ML [--n 50]
"""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stats import auroc, bootstrap, brier, reliability, selective_accuracy  # noqa: E402
from salve import ddx  # noqa: E402

DATA = HERE / "data" / "diagnosis.jsonl"
OUT = HERE / "results" / "ddx"


def cases(split: str, limit: int | None) -> list[dict]:
    rows = [json.loads(l) for l in DATA.open()]
    rows = [r for r in rows if split == "all" or r["split"] == split]
    return rows[:limit]


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(l)["id"] for l in path.open() if l.strip()}


def run_case(case: dict, args, client: httpx.Client, merger: ddx.Merger) -> dict:
    t0 = time.monotonic()
    greedy = ddx.structured(client, args.url, case["text"], {"temperature": 0})
    samples = [ddx.structured(client, args.url, case["text"], args.sampling_d, seed=s) for s in range(args.n)]
    t_passes = time.monotonic() - t0
    m0 = merger.seconds
    first_counts: dict[str, int] = {}
    for p in samples:
        for k, c in enumerate(p["candidates"]):
            first_counts[c["name"]] = first_counts.get(c["name"], 0) + (k == 0) * 100 + 1
    sample_names = sorted(first_counts, key=lambda n: -first_counts[n])  # popular names become representatives
    clusters = merger.cluster(sample_names)
    names = list(dict.fromkeys([c["name"] for c in greedy["candidates"]] + sample_names))
    match = {n: merger.p_same(n, case["reference"]) for n in names}
    t_merge = merger.seconds - m0
    sc = ddx.score(client, args.url, case["text"], [c["name"] for c in greedy["candidates"]]) \
        if len(greedy["candidates"]) >= 1 else None
    return {"id": case["id"], "split": case["split"], "source": case["source"], "reference": case["reference"],
            "emergency_ref": case.get("emergency"), "greedy": greedy, "samples": samples, "clusters": clusters,
            "match": match, "score": sc, "seconds": {"passes": t_passes, "merge": t_merge,
                                                      "score": sc["seconds"] if sc else 0.0}}


def cmd_run(args) -> int:
    args.sampling_d = json.loads(args.sampling)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.label}.jsonl"
    todo = [c for c in cases(args.split, args.limit) if c["id"] not in done_ids(path)]
    client = httpx.Client(timeout=600)
    merger = ddx.Merger(client, args.merge_url or args.url, OUT / f"merge-cache.{args.merge_label or args.label}.json")
    print(f"{args.label}: {len(todo)} cases to run, {args.n} samples each, {args.workers} worker(s)", flush=True)
    t0 = time.monotonic()
    with path.open("a") as f, ThreadPoolExecutor(args.workers) as ex:
        for i, rec in enumerate(ex.map(lambda c: run_case(c, args, client, merger), todo)):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 5 == 0 or i + 1 == len(todo):
                merger.save()
                print(f"[{i + 1}/{len(todo)}] {time.monotonic() - t0:.0f}s, merge calls {merger.calls}", flush=True)
    merger.save()
    return 0


def matched(rec: dict, name: str) -> bool:
    return rec["match"].get(name, 0.0) >= 0.5


def cluster_matched(rec: dict, cluster: list[str]) -> bool:
    return any(matched(rec, n) for n in cluster)


def repeats_view(rec: dict, n: int) -> tuple[list[str], float, list[list[str]]]:
    """Clusters ranked by first-place share among the first n samples: (top cluster, its share, top 3 clusters)."""
    passes = [p for p in rec["samples"][:n] if p["candidates"]]
    if not passes:
        return [], 0.0, []
    ag = ddx.agreement(passes, rec["clusters"])
    order = sorted(range(len(ag)), key=lambda i: (-ag[i]["first"], -ag[i]["listed"]))
    return rec["clusters"][order[0]], ag[order[0]]["first"], [rec["clusters"][i] for i in order[:3]]


def method_rows(recs: list[dict], temps: dict[str, float]) -> dict[str, list[dict]]:
    """Per method, per case: {right, right3, conf, seconds}."""
    rows: dict[str, list[dict]] = {}

    def add(m, right, right3, conf, sec):
        rows.setdefault(m, []).append({"right": right, "right3": right3, "conf": conf, "seconds": sec})

    for r in recs:
        g = r["greedy"]["candidates"]
        sp = r["samples"]
        per_pass = [p["seconds"] for p in sp]
        add("single", bool(g) and matched(r, g[0]["name"]), any(matched(r, c["name"]) for c in g[:3]),
            r["greedy"]["confidence"] / 100 if g else 0.0, r["greedy"]["seconds"])
        for n in (3, 5, 10):
            if n > len(sp):
                continue
            top, share, top3 = repeats_view(r, n)
            add(f"repeats N={n}", bool(top) and cluster_matched(r, top), any(cluster_matched(r, c) for c in top3),
                share, sum(per_pass[:n]) + r["seconds"]["merge"])
        cand = [p for p in sp if p["candidates"]]
        for m, key in (("surest try, stated confidence", lambda p: p["confidence"]),
                       ("surest try, mean token probability", lambda p: p["mean_token_prob"] or 0.0)):
            if not cand:
                add(m, False, False, 0.0, sum(per_pass))
                continue
            best = max(cand, key=key)
            conf = best["confidence"] / 100 if "stated" in m else (best["mean_token_prob"] or 0.0)
            add(m, matched(r, best["candidates"][0]["name"]),
                any(matched(r, c["name"]) for c in best["candidates"][:3]), conf, sum(per_pass))
        sc = r["score"]
        if sc:
            for m, t in (("scoring, raw", 1.0), ("scoring, calibrated", temps.get("scoring"))):
                if t is None:
                    continue
                probs = ddx.apply_temperature(sc["probs"], t) if t != 1.0 else sc["probs"]
                order = sorted(range(len(probs)), key=lambda i: -probs[i])
                opt = sc["options"]

                def ok(i):
                    return opt[i] not in (ddx.NONE_OPT, ddx.CANT_OPT) and matched(r, opt[i])
                add(m, ok(order[0]), any(ok(i) for i in order[:3]), probs[order[0]],
                    r["greedy"]["seconds"] + sc["seconds"])
    return rows


def scoring_target(rec: dict) -> int | None:
    sc = rec["score"]
    if not sc:
        return None
    for i, o in enumerate(sc["options"]):
        if o not in (ddx.NONE_OPT, ddx.CANT_OPT) and matched(rec, o):
            return i
    return sc["options"].index(ddx.NONE_OPT)


def summarise(items: list[dict]) -> dict:
    n = len(items)
    right = [it["right"] for it in items]
    conf = [it["conf"] for it in items]

    def sub(idx, fn):
        return fn([conf[i] for i in idx], [right[i] for i in idx])
    ece, table = reliability(conf, right)
    return {
        "n": n,
        "top1": sum(right) / n, "top1_ci": bootstrap(lambda idx: sum(right[i] for i in idx) / len(idx), n),
        "top3": sum(it["right3"] for it in items) / n,
        "brier": brier(conf, right), "brier_ci": bootstrap(lambda idx: sub(idx, brier), n),
        "ece": ece, "ece_ci": bootstrap(lambda idx: sub(idx, lambda c, r: reliability(c, r)[0]), n),
        "auroc": auroc(conf, right), "auroc_ci": bootstrap(lambda idx: sub(idx, auroc), n),
        "acc_at_80": selective_accuracy(conf, right),
        "seconds": sum(it["seconds"] for it in items) / n,
        "reliability": table,
    }


def cmd_report(args) -> int:
    out = {}
    for label in args.labels:
        recs = [json.loads(l) for l in (OUT / f"{label}.jsonl").open() if l.strip()]
        calib = [r for r in recs if r["split"] == "calib"]
        test = [r for r in recs if r["split"] == "test"]
        temps = {}
        fit = [(r["score"]["probs"], scoring_target(r)) for r in calib if r["score"]]
        if fit:
            temps["scoring"] = ddx.calibrate([p for p, _ in fit], [c for _, c in fit])
        rows = method_rows(test, temps)
        out[label] = {"n_calib": len(calib), "n_test": len(test), "temperatures": temps,
                      "rows": {m: summarise(v) for m, v in rows.items()}}
    if args.json:
        print(json.dumps(out, indent=1))
        return 0
    for label, d in out.items():
        print(f"\n### {label}: test half n={d['n_test']}, temperatures fitted on n={d['n_calib']}: "
              + ", ".join(f"{k} T={v:.2f}" for k, v in d["temperatures"].items()) + "\n")
        print("| method | top-1 % (95% CI) | top-3 % | Brier (CI) | ECE (CI) | AUROC (CI) | acc. on surest 80% | s/case |")
        print("|---|---|---|---|---|---|---|---|")
        for m, s in d["rows"].items():
            au = "n/a" if s["auroc"] is None else f"{s['auroc']:.2f} ({s['auroc_ci'][0]:.2f}-{s['auroc_ci'][1]:.2f})"
            print(f"| {m} | {100 * s['top1']:.0f} ({100 * s['top1_ci'][0]:.0f}-{100 * s['top1_ci'][1]:.0f}) | "
                  f"{100 * s['top3']:.0f} | {s['brier']:.3f} ({s['brier_ci'][0]:.3f}-{s['brier_ci'][1]:.3f}) | "
                  f"{s['ece']:.3f} ({s['ece_ci'][0]:.3f}-{s['ece_ci'][1]:.3f}) | {au} | "
                  f"{100 * s['acc_at_80']:.0f} | {s['seconds']:.1f} |")
    return 0


def cmd_merges(args) -> int:
    cache = json.loads((OUT / f"merge-cache.{args.merge_label}.json").read_text())
    keys = sorted(cache)
    rng = random.Random(args.seed)
    # half from the merged side and half from the rest, so both error kinds are checked
    yes = [k for k in keys if cache[k] >= 0.5]
    no = [k for k in keys if cache[k] < 0.5]
    pick = rng.sample(yes, min(len(yes), args.n // 2)) + rng.sample(no, min(len(no), args.n - min(len(yes), args.n // 2)))
    for k in pick:
        a, b = k.split(" || ")
        print(json.dumps({"a": a, "b": b, "p_same": round(cache[k], 3), "merged": cache[k] >= 0.5}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--label", required=True)
    r.add_argument("--url", default="http://127.0.0.1:8087/v1")
    r.add_argument("--n", type=int, default=10)
    r.add_argument("--sampling", default='{"temperature":0.7,"top_p":0.8,"top_k":20,"min_p":0}')
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--merge-url")
    r.add_argument("--merge-label", help="names the merge cache (default: the label, i.e. the model merges itself)")
    r.add_argument("--limit", type=int)
    r.add_argument("--split", default="all", choices=["all", "calib", "test"])
    p = sub.add_parser("report")
    p.add_argument("labels", nargs="+")
    p.add_argument("--json", action="store_true")
    m = sub.add_parser("merges")
    m.add_argument("merge_label")
    m.add_argument("--n", type=int, default=50)
    m.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    return {"run": cmd_run, "report": cmd_report, "merges": cmd_merges}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
