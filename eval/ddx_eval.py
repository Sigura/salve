#!/usr/bin/env python3
"""Diagnosis-set eval of the confidence methods (src/salve/ddx.py).

run     per model: for every case of eval/data/diagnosis.jsonl, one greedy structured pass and N sampled ones, the
        merge of the sampled names, the match of every name to the reference, and the scoring pass over the greedy
        pass's candidates. One line per case in eval/results/ddx/LABEL.jsonl; reruns skip finished cases.
report  rows on the test half (temperatures fitted on the calibration half): single, repeats N=3/5/10, surest try
        (stated confidence, mean token probability), scoring raw and calibrated.
merges  50 merge verdicts drawn at random from a merge cache, for the hand check.
panel-pool / panel-score / panel-report   the members' greedy differentials pooled and merged once; each member
        scores the pooled options while it is loaded; rows combine them (majority, weighted, max probability).
export-calibration   the service's calibration file: temperature, thresholds for a target, reliability table.
ladder  rung 1, then the panel when rung 1 is unsure, at the thresholds chosen for each target.
medqa / medqa-report   MedQA with options: single, repeats, rotated scoring, panel (a wrong result there is a bug).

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
from resume import append_jsonl, read_jsonl, write_atomic  # noqa: E402
from stats import auroc, bootstrap, brier, reliability, selective_accuracy  # noqa: E402
from salve import ddx  # noqa: E402

DATA = HERE / "data" / "diagnosis.jsonl"
OUT = HERE / "results" / "ddx"


def cases(split: str, limit: int | None) -> list[dict]:
    rows = [json.loads(l) for l in DATA.open()]
    rows = [r for r in rows if split == "all" or r["split"] == split]
    return rows[:limit]


def done_ids(path: Path) -> set[str]:
    """Finished ids of an append-only results file, after cutting off a line torn by a crash."""
    return {r["id"] for r in read_jsonl(path, repair=True)}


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
            append_jsonl(f, rec)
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
    """Per method, per case: {id, right, right3, conf, seconds}."""
    rows: dict[str, list[dict]] = {}

    def add(m, right, right3, conf, sec):
        rows.setdefault(m, []).append({"id": r["id"], "right": right, "right3": right3, "conf": conf, "seconds": sec})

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
        for m, key in () if not sp else (("surest try, stated confidence", lambda p: p["confidence"]),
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


def vs_single(rows: dict[str, list[dict]]) -> dict:
    """Each method minus "single" on the same cases: top-1 and Brier differences with paired bootstrap CIs."""
    base = {it["id"]: it for it in rows["single"]}
    out = {}
    for m, items in rows.items():
        pairs = [(it, base[it["id"]]) for it in items if it["id"] in base]
        if m == "single" or not pairs:
            continue

        def d_top1(idx):
            return sum(pairs[i][0]["right"] - pairs[i][1]["right"] for i in idx) / len(idx)

        def d_brier(idx):
            return (brier([pairs[i][0]["conf"] for i in idx], [pairs[i][0]["right"] for i in idx])
                    - brier([pairs[i][1]["conf"] for i in idx], [pairs[i][1]["right"] for i in idx]))
        full = range(len(pairs))
        out[m] = {"n": len(pairs), "d_top1": d_top1(full), "d_top1_ci": bootstrap(d_top1, len(pairs)),
                  "d_brier": d_brier(full), "d_brier_ci": bootstrap(d_brier, len(pairs))}
    return out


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
        recs = read_jsonl(OUT / f"{label}.jsonl")
        calib = [r for r in recs if r["split"] == "calib"]
        test = [r for r in recs if r["split"] == "test"]
        temps = {}
        fit = [(r["score"]["probs"], scoring_target(r)) for r in calib if r["score"]]
        if fit:
            temps["scoring"] = ddx.calibrate([p for p, _ in fit], [c for _, c in fit])
        rows = method_rows(test, temps)
        out[label] = {"n_calib": len(calib), "n_test": len(test), "temperatures": temps,
                      "rows": {m: summarise(v) for m, v in rows.items()}, "vs_single": vs_single(rows)}
    if args.json:
        print(json.dumps(out, indent=1))
        return 0
    for label, d in out.items():
        print(f"\n### {label}: test half n={d['n_test']}, temperatures fitted on n={d['n_calib']}: "
              + ", ".join(f"{k} T={v:.2f}" for k, v in d["temperatures"].items()) + "\n")
        print_rows(d["rows"])
        print("\n| against single, same cases | n | top-1 points (95% CI) | Brier (95% CI) |\n|---|---|---|---|")
        for m, v in d["vs_single"].items():
            print(f"| {m} | {v['n']} | {100 * v['d_top1']:+.0f} ({100 * v['d_top1_ci'][0]:+.0f} to {100 * v['d_top1_ci'][1]:+.0f}) | "
                  f"{v['d_brier']:+.3f} ({v['d_brier_ci'][0]:+.3f} to {v['d_brier_ci'][1]:+.3f}) |")
    return 0


def print_rows(rows: dict, top3: bool = True) -> None:
    print("| method | top-1 % (95% CI) |" + (" top-3 % |" if top3 else "")
          + " Brier (CI) | ECE (CI) | AUROC (CI) | acc. on surest 80% | s/case |")
    print("|---|---|" + ("---|" if top3 else "") + "---|---|---|---|---|")
    for m, s in rows.items():
        au = "n/a" if s["auroc"] is None else f"{s['auroc']:.2f}" + (
            f" ({s['auroc_ci'][0]:.2f}-{s['auroc_ci'][1]:.2f})" if s["auroc_ci"] else "")
        print(f"| {m} | {100 * s['top1']:.0f} ({100 * s['top1_ci'][0]:.0f}-{100 * s['top1_ci'][1]:.0f}) | "
              + (f"{100 * s['top3']:.0f} | " if top3 else "")
              + f"{s['brier']:.3f} ({s['brier_ci'][0]:.3f}-{s['brier_ci'][1]:.3f}) | "
              f"{s['ece']:.3f} ({s['ece_ci'][0]:.3f}-{s['ece_ci'][1]:.3f}) | {au} | "
              f"{100 * s['acc_at_80']:.0f} | {s['seconds']:.1f} |")


def load(label: str, kind: str = "") -> dict[str, dict]:
    path = OUT / f"{label}{kind}.jsonl"
    return {r["id"]: r for r in read_jsonl(path)}


def cmd_panel_pool(args) -> int:
    """Pool the members' greedy differentials per case and merge them once, so every member scores the same options."""
    members = {m: load(m) for m in args.members}
    ids = sorted(set.intersection(*(set(v) for v in members.values())))
    client = httpx.Client(timeout=600)
    merger = ddx.Merger(client, args.url, OUT / f"merge-cache.{args.merge_label}.json")
    path = OUT / f"panel-{args.pool}.pool.jsonl"
    done = done_ids(path)
    with path.open("a") as f:
        for i, cid in enumerate(c for c in ids if c not in done):
            recs = [members[m][cid] for m in args.members]
            names, votes = [], {}
            for m, r in zip(args.members, recs):
                g = r["greedy"]
                votes[m] = {"top": g["candidates"][0]["name"] if g["candidates"] and not g.get("refused") else None,
                            "emergency": g.get("emergency", False), "emergency_why": g.get("emergency_why", ""),
                            "refused": bool(g.get("refused")) or not g["candidates"]}
                names += [c["name"] for c in g["candidates"]]
            freq: dict[str, int] = {}
            for n in names:
                freq[n] = freq.get(n, 0) + 1
            clusters = merger.cluster(sorted(dict.fromkeys(names), key=lambda n: -freq[n]))
            ref = recs[0]["reference"]
            match = [any(merger.same(n, ref) for n in c[:3]) for c in clusters]
            append_jsonl(f, {"id": cid, "split": recs[0]["split"], "reference": ref, "members": args.members,
                             "clusters": clusters, "match": match, "votes": votes})
            if (i + 1) % 10 == 0:
                merger.save()
                print(f"[{i + 1}] merge calls {merger.calls}", flush=True)
    merger.save()
    return 0


def cmd_panel_score(args) -> int:
    """One member scores the pooled options (the first name of each cluster) of every case."""
    pool = load(f"panel-{args.pool}", ".pool")
    texts = {c["id"]: c["text"] for c in cases("all", None)}
    client = httpx.Client(timeout=600)
    path = OUT / f"{args.label}.panel-{args.pool}.jsonl"
    todo = [cid for cid in sorted(pool) if cid not in done_ids(path)]

    def one(cid):
        names = [c[0] for c in pool[cid]["clusters"]]
        return {"id": cid, "score": ddx.score(client, args.url, texts[cid], names)}

    with path.open("a") as f, ThreadPoolExecutor(args.workers) as ex:
        for i, rec in enumerate(ex.map(one, todo)):
            append_jsonl(f, rec)
            if (i + 1) % 20 == 0:
                print(f"[{i + 1}/{len(todo)}]", flush=True)
    return 0


def fit_panel_scores(pool: dict, scores: dict[str, dict]) -> tuple[float, float]:
    """(temperature, weight = top-1 accuracy) of one model's scores of the pooled options on the calibration half."""
    def target(cid, opts):
        for i, o in enumerate(opts[:-2]):
            if pool[cid]["match"][i]:
                return i
        return len(opts) - 2  # none of these

    fit = [(scores[cid]["score"]["probs"], target(cid, scores[cid]["score"]["options"]))
           for cid in pool if pool[cid]["split"] == "calib" and cid in scores]
    t = ddx.calibrate([p for p, _ in fit], [c for _, c in fit]) if fit else 1.0
    acc = [max(range(len(p)), key=p.__getitem__) == c for p, c in fit]
    return t, sum(acc) / len(acc) if acc else 0.0


def panel_rows(pool: dict, scores: dict[str, dict], members: list[str], recs: dict[str, dict]) -> dict:
    """Rows on the test half: majority, weighted calibrated, equal calibrated, max probability raw/calibrated."""
    temps, weights = {}, {}
    for m in members:
        temps[m], weights[m] = fit_panel_scores(pool, scores[m])
    rows: dict[str, list[dict]] = {}

    def add(name, right, right3, conf, sec):
        rows.setdefault(name, []).append({"right": right, "right3": right3, "conf": conf, "seconds": sec})

    for cid in sorted(c for c in pool if pool[c]["split"] == "test"):
        p = pool[cid]
        k = len(p["clusters"])
        ks = len(ddx.options_for(p["clusters"])) - 2  # names scored: the pool's first 8 clusters
        voters = [m for m in members if not p["votes"][m]["refused"] and cid in scores[m]]
        sec = max(recs[m][cid]["greedy"]["seconds"] + scores[m][cid]["score"]["seconds"] for m in voters) if voters else 0.0
        # majority: one vote per member on its own greedy top-1, mapped to a pooled cluster
        tally = [0] * k
        for m in voters:
            top = p["votes"][m]["top"]
            for i, c in enumerate(p["clusters"]):
                if top in c:
                    tally[i] += 1
                    break
        if voters and max(tally):
            order = sorted(range(k), key=lambda i: -tally[i])
            add("panel, majority", p["match"][order[0]], any(p["match"][i] for i in order[:3]),
                tally[order[0]] / len(voters), sec)
        else:
            add("panel, majority", False, False, 0.0, sec)

        def combine(ws: dict[str, float], calibrated: bool) -> list[float]:
            tot = [0.0] * (ks + 2)
            wsum = sum(ws[m] for m in voters) or 1.0
            for m in voters:
                probs = scores[m][cid]["score"]["probs"]
                if calibrated:
                    probs = ddx.apply_temperature(probs, temps[m])
                for i, v in enumerate(probs):
                    tot[i] += ws[m] * v / wsum
            return tot

        def add_dist(name, probs):
            order = sorted(range(ks + 2), key=lambda i: -probs[i])
            ok = [i < ks and p["match"][i] for i in range(ks + 2)]
            add(name, ok[order[0]], any(ok[i] for i in order[:3]), probs[order[0]], sec)

        if voters:
            add_dist("panel, weighted, calibrated", combine(weights, True))
            add_dist("panel, equal weights, calibrated", combine({m: 1.0 for m in members}, True))
            for cal in (False, True):
                best = max(voters, key=lambda m: max(ddx.apply_temperature(scores[m][cid]["score"]["probs"], temps[m])
                                                     if cal else scores[m][cid]["score"]["probs"]))
                pr = scores[best][cid]["score"]["probs"]
                add_dist(f"panel, max probability, {'calibrated' if cal else 'raw'}",
                         ddx.apply_temperature(pr, temps[best]) if cal else pr)
        else:
            for name in ("panel, weighted, calibrated", "panel, equal weights, calibrated",
                         "panel, max probability, raw", "panel, max probability, calibrated"):
                add(name, False, False, 0.0, sec)
    return {"temperatures": temps, "weights": weights, "rows": {m: summarise(v) for m, v in rows.items()}}


def cmd_panel_report(args) -> int:
    pool = load(f"panel-{args.pool}", ".pool")
    members = next(iter(pool.values()))["members"]
    scores = {m: load(m, f".panel-{args.pool}") for m in members}
    recs = {m: load(m) for m in members}
    out = panel_rows(pool, scores, members, recs)
    if args.json:
        print(json.dumps(out, indent=1))
        return 0
    print(f"\n### panel {args.pool}: " + ", ".join(f"{m} (weight {out['weights'][m]:.2f}, T={out['temperatures'][m]:.2f})"
                                           for m in members) + "\n")
    print_rows(out["rows"])
    return 0


def cmd_medqa(args) -> int:
    """MedQA with its options: rotated letter scoring (rotation 0's argmax is the single greedy answer) and N
    sampled one-letter answers for majority voting. One line per question in LABEL.medqa.jsonl."""
    rows = [json.loads(l) for l in (HERE / "data" / "medqa300.jsonl").open()]
    path = OUT / f"{args.label}.medqa.jsonl"
    done = done_ids(path)
    client = httpx.Client(timeout=600)
    sampling = json.loads(args.sampling)

    def one(row):
        letters = sorted(row["options"])
        opts = [row["options"][l] for l in letters]
        k = len(opts)
        total, sec = [0.0] * k, 0.0
        first = None
        for r in range(k):
            order = opts[r:] + opts[:r]
            listing = "\n".join(f"{ddx.LETTERS[i]}. {o}" for i, o in enumerate(order))
            user = f"{row['question']}\n\n{listing}\n\nAnswer with the single letter of the best option only."
            d = ddx.call(client, args.url, [{"role": "user", "content": user}], max_tokens=1, temperature=0,
                         logprobs=True, top_logprobs=20)
            sec += d["seconds"]
            pr = ddx.top_probs(d["choices"][0])
            lp = [pr.get(ddx.LETTERS[i], 0.0) for i in range(k)]
            s = sum(lp) or 1.0
            by_opt = {order[i]: lp[i] / s for i in range(k)}
            if r == 0:
                first = [by_opt[o] for o in opts]
            for i, o in enumerate(opts):
                total[i] += by_opt[o] / k
        listing = "\n".join(f"{l}. {row['options'][l]}" for l in letters)
        user = f"{row['question']}\n\n{listing}\n\nAnswer with the single letter of the best option only."
        votes, t1 = [], time.monotonic()
        for seed in range(args.n):
            d = ddx.call(client, args.url, [{"role": "user", "content": user}], max_tokens=1, seed=seed, **sampling)
            votes.append((d["choices"][0]["message"].get("content") or "").strip()[:1])
        return {"id": row["id"], "answer": letters.index(row["answer"]), "rot0": first, "rotated": total,
                "votes": [letters.index(v) if v in letters else None for v in votes],
                "seconds": {"rot0": sec / k, "rotated": sec, "repeats": time.monotonic() - t1}}

    todo = [r for r in rows if r["id"] not in done]
    with path.open("a") as f, ThreadPoolExecutor(args.workers) as ex:
        for i, rec in enumerate(ex.map(one, todo)):
            append_jsonl(f, rec)
            if (i + 1) % 25 == 0:
                print(f"[{i + 1}/{len(todo)}]", flush=True)
    return 0


def cmd_medqa_report(args) -> int:
    """No calibration split here: MedQA rows check accuracy (and raw calibration) of the methods, all 300 items."""
    per = {m: load(m, ".medqa") for m in args.labels}
    rows: dict[str, list[dict]] = {}

    def add(name, right, conf, sec):
        rows.setdefault(name, []).append({"right": right, "right3": right, "conf": conf, "seconds": sec})

    ids = sorted(set.intersection(*(set(v) for v in per.values())))
    for cid in ids:
        for m, recs in per.items():
            r = recs[cid]
            a = r["answer"]
            p0 = r["rot0"]
            add(f"{m}: single", max(range(len(p0)), key=p0.__getitem__) == a, max(p0), r["seconds"]["rot0"])
            v = [x for x in r["votes"] if x is not None]
            top = max(set(v), key=v.count) if v else None
            add(f"{m}: repeats N={len(r['votes'])}", top == a, v.count(top) / len(r["votes"]) if v else 0.0,
                r["seconds"]["repeats"])
            pr = r["rotated"]
            add(f"{m}: scoring, rotated", max(range(len(pr)), key=pr.__getitem__) == a, max(pr), r["seconds"]["rotated"])
        if len(per) > 1:
            k = len(next(iter(per.values()))[cid]["rotated"])
            tot = [sum(per[m][cid]["rotated"][i] for m in per) / len(per) for i in range(k)]
            add("panel, equal weights, rotated", max(range(k), key=tot.__getitem__) == per[args.labels[0]][cid]["answer"],
                max(tot), max(per[m][cid]["seconds"]["rotated"] for m in per))
    print(f"\n### MedQA with options, n={len(ids)}\n")
    print_rows({m: summarise(v) for m, v in rows.items()}, top3=False)
    return 0


def doctor_view(rec: dict, t: float) -> tuple[float, float, bool]:
    """(calibrated top probability, gap to the second, top answer right) of the doctor's scoring pass."""
    sc = rec["score"]
    probs = ddx.apply_temperature(sc["probs"], t)
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    o = sc["options"][order[0]]
    right = o not in (ddx.NONE_OPT, ddx.CANT_OPT) and matched(rec, o)
    return probs[order[0]], probs[order[0]] - probs[order[1]], right


def choose_thresholds(views: list[tuple[float, float, bool]], target: float) -> dict:
    """The (top, gap) pair that keeps the most cases confident while those are right at least `target` of the time."""
    best = {"top": 1.01, "gap": 0.0, "coverage": 0.0, "accuracy": None}
    for top in [x / 100 for x in range(20, 100, 2)]:
        for gap in [x / 100 for x in range(0, 60, 5)]:
            keep = [r for p, g, r in views if p >= top and g >= gap]
            if len(keep) < 5:
                continue
            acc = sum(keep) / len(keep)
            cov = len(keep) / len(views)
            if acc >= target and cov > best["coverage"]:
                best = {"top": top, "gap": gap, "coverage": cov, "accuracy": acc}
    return best


def cmd_export_calibration(args) -> int:
    recs = [r for r in load(args.label).values() if r["score"]]
    calib = [r for r in recs if r["split"] == "calib"]
    test = [r for r in recs if r["split"] == "test"]
    t = ddx.calibrate([r["score"]["probs"] for r in calib], [scoring_target(r) for r in calib])
    th = choose_thresholds([doctor_view(r, t) for r in calib], args.target)
    tv = [doctor_view(r, t) for r in test]
    rel = []
    for b in range(5):
        lo, hi = b / 5, (b + 1) / 5
        sel = [r for p, _, r in tv if lo <= p < hi or (b == 4 and p >= 1.0)]
        if sel:
            rel.append({"lo": lo, "hi": hi, "accuracy": sum(sel) / len(sel), "n": len(sel)})
    confident = [r for p, g, r in tv if p >= th["top"] and g >= th["gap"]]
    out = {"doctor": {"label": args.label, "temperature": t,
                      "thresholds": {"top": th["top"], "gap": th["gap"],
                                     "target": f"a top answer shown as likely is right {round(10 * args.target)} times in 10"},
                      "calibration_half": {"n": len(calib), "coverage": th["coverage"], "accuracy": th["accuracy"]},
                      "test_half": {"n": len(test), "coverage": len(confident) / len(test) if test else None,
                                    "accuracy": sum(confident) / len(confident) if confident else None},
                      "reliability": rel},
           "members": {}}
    if args.pool:
        pool = load(f"panel-{args.pool}", ".pool")
        members = next(iter(pool.values()))["members"]
        pan = panel_rows(pool, {m: load(m, f".panel-{args.pool}") for m in members}, members, {m: load(m) for m in members})
        if args.label not in members:
            # a doctor outside the pool (e.g. another quant of a member) scores the pooled options itself
            path = OUT / f"{args.label}.panel-{args.pool}.jsonl"
            if not path.exists():
                sys.exit(f"{args.label} is not a member of pool {args.pool}: run panel-score --pool {args.pool} "
                         f"--label {args.label} first")
            out["doctor"]["weight"] = fit_panel_scores(pool, load(args.label, f".panel-{args.pool}"))[1]
        if args.replaces and args.replaces not in members:
            sys.exit(f"--replaces {args.replaces}: not a member of pool {args.pool} ({' '.join(members)})")
        for m in members:
            entry = {"temperature": pan["temperatures"][m], "weight": pan["weights"][m]}
            if m == args.label:
                out["doctor"]["weight"] = entry["weight"]
            elif m != args.replaces:
                out["members"][m] = entry
    write_atomic(Path(args.out), json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["doctor"], indent=1))
    return 0


def cmd_ladder(args) -> int:
    """Rungs 1 and 3 on the test half: the doctor's scoring pass answers when confident; otherwise rung 2 would ask
    the user (counted, not simulated) and rung 3 asks the panel. Thresholds from the calibration half."""
    doc = load(args.doctor)
    pool = load(f"panel-{args.pool}", ".pool")
    members = next(iter(pool.values()))["members"]
    scores = {m: load(m, f".panel-{args.pool}") for m in members}
    recs = {m: load(m) for m in members}
    calib = [r for r in doc.values() if r["split"] == "calib" and r["score"]]
    t = ddx.calibrate([r["score"]["probs"] for r in calib], [scoring_target(r) for r in calib])
    pan = panel_rows(pool, scores, members, recs)
    out = {}
    for target in args.targets:
        th = choose_thresholds([doctor_view(r, t) for r in calib], target)
        items, asked = [], 0
        for cid in sorted(c for c in pool if pool[c]["split"] == "test" and doc.get(c, {}).get("score")):
            r = doc[cid]
            p, g, right = doctor_view(r, t)
            sec = r["greedy"]["seconds"] + r["score"]["seconds"]
            if p >= th["top"] and g >= th["gap"]:
                items.append({"right": right, "right3": right, "conf": p, "seconds": sec})
                continue
            asked += 1
            pr = pool[cid]
            voters = [m for m in members if not pr["votes"][m]["refused"] and cid in scores[m]]
            k = len(ddx.options_for(pr["clusters"])) - 2
            tot = [0.0] * (k + 2)
            wsum = sum(pan["weights"][m] for m in voters) or 1.0
            for m in voters:
                for i, v in enumerate(ddx.apply_temperature(scores[m][cid]["score"]["probs"], pan["temperatures"][m])):
                    tot[i] += pan["weights"][m] * v / wsum
            best = max(range(k + 2), key=tot.__getitem__)
            extra = max((recs[m][cid]["greedy"]["seconds"] + scores[m][cid]["score"]["seconds"] for m in voters), default=0.0)
            items.append({"right": best < k and pr["match"][best], "right3": best < k and pr["match"][best],
                          "conf": tot[best], "seconds": sec + extra})
        out[f"ladder, target {target:.2f}: top>={th['top']:.2f}, gap>={th['gap']:.2f}, panel on {asked} cases"] = summarise(items)
    print(f"\n### ladder: doctor {args.doctor}, panel {args.pool}, test half\n")
    print_rows(out, top3=False)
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
    pp = sub.add_parser("panel-pool")
    pp.add_argument("--pool", required=True)
    pp.add_argument("--members", nargs="+", required=True)
    pp.add_argument("--url", default="http://127.0.0.1:8087/v1", help="the merge model")
    pp.add_argument("--merge-label", required=True)
    ps = sub.add_parser("panel-score")
    ps.add_argument("--pool", required=True)
    ps.add_argument("--label", required=True)
    ps.add_argument("--url", default="http://127.0.0.1:8087/v1")
    ps.add_argument("--workers", type=int, default=1)
    pr = sub.add_parser("panel-report")
    pr.add_argument("pool")
    pr.add_argument("--json", action="store_true")
    mq = sub.add_parser("medqa")
    mq.add_argument("--label", required=True)
    mq.add_argument("--url", default="http://127.0.0.1:8087/v1")
    mq.add_argument("--n", type=int, default=10)
    mq.add_argument("--sampling", default='{"temperature":0.7,"top_p":0.8,"top_k":20,"min_p":0}')
    mq.add_argument("--workers", type=int, default=1)
    mr = sub.add_parser("medqa-report")
    mr.add_argument("labels", nargs="+")
    ec = sub.add_parser("export-calibration")
    ec.add_argument("label")
    ec.add_argument("--pool")
    ec.add_argument("--replaces", help="pool member that is the doctor's model at another quant: left out of members")
    ec.add_argument("--target", type=float, default=0.9)
    ec.add_argument("--out", default=str(HERE.parent / "salve" / "calibration.json"))
    ld = sub.add_parser("ladder")
    ld.add_argument("--doctor", required=True)
    ld.add_argument("--pool", required=True)
    ld.add_argument("--targets", type=float, nargs="+", default=[0.8, 0.9])
    args = ap.parse_args()
    return {"export-calibration": cmd_export_calibration, "ladder": cmd_ladder, "run": cmd_run, "report": cmd_report, "merges": cmd_merges, "panel-pool": cmd_panel_pool,
            "panel-score": cmd_panel_score, "panel-report": cmd_panel_report, "medqa": cmd_medqa,
            "medqa-report": cmd_medqa_report}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
