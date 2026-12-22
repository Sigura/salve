#!/usr/bin/env python3
"""The research eval on eval/data/research.jsonl (see eval/research_set.py).

run     every question x seed through the research loop; one trace per run in
        eval/results/research/<label>/seed<k>/<id>.json (plan, hits, notes with the text each was read on, answer,
        seconds, error). Resumable: finished traces are kept, failed ones run again.
score   judges each trace: "fact right" (the answer states the reference fact) and "quality" (share of the answer's
        cited sentences that the cited source text supports). Deterministic: "reference found" (the reference is
        among the loop's sources). Appends to eval/results/research/<label>/scores.jsonl; resumable.
report  per split: means with per-seed values, solved in all seeds, seconds; with --base, the paired difference
        per question with a bootstrap interval. Traces record their servers (model file, build, slots, sampling),
        rules and prompt hashes and commit, score rows their judge; two labels whose records differ are paired only
        with --allow-diff, and the report prints what differs.
replay  one role again on another label's stored traces: `reader` re-reads the stored texts and writes, `writer`
        writes from the stored notes (the planner's replay is a `run` with --rules). The new traces go to --label;
        score and report them with --base set to the stored label.
review  replays the reviewer (--reviewer-url) over a label's stored answers: its flagged sentences against the judge's
        support verdicts per cited sentence (positive = unsupported): sensitivity, specificity, balanced accuracy.
        Flags are kept in eval/results/research/<label>/review-<reviewer name>.jsonl.
failures  per role on dev only (rules are written from these, never from held-out questions): planner (the
        reference is in no hit), reader (the reference was read; its note is irrelevant or, judged, misses the fact),
        writer (the reference note has the fact and the answer is judged wrong; cited sentences judged unsupported),
        gate (failures at turn 0, sentences still stripped after the rewrites). Judged parts need `score` first.
gate    replays the gate (salve.research.check) over a label's stored answers, without the model: per cited sentence
        flagged or not against the judge's support verdict (catch share, false alarms), and over reference answers
        (each item's fact cited to its reference text), where it must flag nothing. Judge verdicts are kept in
        eval/results/research/<label>/gate_support.jsonl.
support-check  each support judge (SUPPORT_JUDGES) on a label's hand-labelled cited sentences
        (support_labels.jsonl): its "no" verdicts and the share the labels call supported. Into
        support_check-<judge>.jsonl.
gate-fact  per answer the gate sent back: the fact verdict on the text before the rewrite against the final one.
same    two labels' runs paired by id and seed: identical answers, and fact verdicts that differ on identical answers.
hop-pick  the model picks papers from each dev run's citation-hop pool (hop.jsonl, links.jsonl from `retrieval`),
        into hop_pick.jsonl; the reference kept per run and question against the loop and the link-count cut.

Eval questions are not anyone's health data, so their traces go to disk; real conversations never do.

usage: eval/research_eval.py run --label NAME [--url URL] [--key-file F] [--seeds 3] [--split heldout|dev|all] [--ids A,B] [--gate] [--rules DIR] [--no-research] [--seed-offset N]
       eval/research_eval.py score --label NAME --judge-url URL [--judge-key-file F] [--judge-model ID] [--workers 4] [--fact-only] [--fact-prompt base|numeric]
       eval/research_eval.py report --label NAME [--base NAME [--allow-diff]] [--split heldout|dev|all]
       eval/research_eval.py replay --role reader|writer --source LABEL --label NAME [--url URL] [--split ...] [--gate] [--rules DIR] [--ids A,B] [--seed-offset N]
           [--reader-url U | --writer-url U]
       eval/research_eval.py review --label NAME --reviewer-url URL [--reviewer-model ID] [--split ...] [--judge-url URL | --labels STEM]
       eval/research_eval.py failures --label NAME [--judge-url URL] [--judge-key-file F]
       eval/research_eval.py gate --label NAME [--split heldout|dev|all] [--judge-url URL] [--judge-key-file F]
       eval/research_eval.py support-check --label NAME --judge-url URL [--judge-key-file F] [--variants base,quote,think]
       eval/research_eval.py hop-pick --label NAME [--url URL]
       eval/research_eval.py same --label NAME --base NAME
       eval/research_eval.py gate-fact --label NAME --judge-url URL
"""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "src"))  # this checkout's salve, not the installed one (a worktree's run)
from llm import Chat, parse_json_object, read_key  # noqa: E402
from research_set import load, source_text  # noqa: E402
from resume import append_jsonl, read_jsonl, write_atomic  # noqa: E402
from search_tape import Tape, TapeMiss, info  # noqa: E402
from stats import bootstrap, sign_test  # noqa: E402

from salve.pipeline import Pipeline, Settings  # noqa: E402
from salve.consilium import Member  # noqa: E402
from salve.research import (GATE_TURNS, HOP_ADD, MAX_SOURCES, OUTCOMES, PER_QUERY, RULES, Research, check, counters, hop,  # noqa: E402
                            links, merge, pick, query_string, search, sentences)

RESULTS = HERE / "results" / "research"
WATCH = HERE / "data" / "research_watch.jsonl"  # questions a judge reads both ways: id, date, why
ITEM_TRIES = 3  # a run question is tried again after a dropped connection, once the doctor answers again
DOCTOR_WAIT = 900  # seconds to wait for the doctor's /health after a dropped connection before stopping the run
CITE_RE = re.compile(r"\[(\d+)\]")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
VERDICT_HEAD_RE = re.compile(r'\s*(?:```(?:json)?\s*)?\{\s*"verdict"\s*:\s*"(yes|no)"')

JUDGE_TRIES = 4

FACT_PROMPT = """You check one answer to a medical question against the fact it must carry.
Reply with one JSON object: {"verdict": "yes" or "no", "why": "<one sentence>"}.
"yes" when the answer states the fact correctly: wording may differ and numbers may be rounded, but the direction,
size and population must match. "no" when the answer leaves the fact out, contradicts it or gets a number wrong."""

# The numeric tolerance rule for fact verdicts (rs-dx-05: "64% and 30% increases" judged as the fact RR 1.46).
FACT_NUMERIC_PROMPT = FACT_PROMPT + """
Numbers: a number in the fact is stated when the answer gives the same measure with the same value, rounded to two
significant figures, or the same value in another form (RR 1.46 is a 46% increase; 0.43 is 43%). Another value for
that measure, or another measure with a different value (a hazard ratio of 1.64 for a risk ratio of 1.46), is a wrong
number."""
FACT_PROMPTS = {"base": FACT_PROMPT, "numeric": FACT_NUMERIC_PROMPT}

SUPPORT_PROMPT = """You check whether one sentence of an answer is supported by the source text it cites.
Reply with one JSON object: {"verdict": "yes" or "no", "why": "<one sentence>"}.
"yes" only when the source text states what the sentence claims, including its numbers and the population. "no" when
the sentence claims more than the text says, changes a number, applies it to another population, or the text does
not say it."""

SUPPORT_QUOTE_PROMPT = """You check whether one sentence of an answer is supported by the source text it cites.
First split the sentence into its claims (the finding, each number, the population or subgroup, the comparator, the
study design) and copy for each the shortest passage of the source text that states it, word for word, or "" when
no passage does. Then decide.
Reply with one JSON object: {"claims": [{"claim": "...", "quote": "..."}], "verdict": "yes" or "no", "why": "<one
sentence>"}.
"yes" when every claim has a quote that states it: wording may differ, numbers may be rounded, and the design or year
may come from the title, year and publication types above the text. "no" when a claim has no such quote: the sentence
claims more than the text says, moves a number to another group, population or definition, or the text does not say
it."""

# name -> (prompt, request params); "base" is the judge every scored row used.
SUPPORT_JUDGES = {
    "base": (SUPPORT_PROMPT, {}),
    "quote": (SUPPORT_QUOTE_PROMPT, {"max_tokens": 2000}),
    "think": (SUPPORT_PROMPT, {"max_tokens": 16000, "temperature": 1.0, "chat_template_kwargs": {"thinking": True}}),
    "quote-think": (SUPPORT_QUOTE_PROMPT, {"max_tokens": 16000, "temperature": 1.0, "chat_template_kwargs": {"thinking": True}}),
}


def items(split: str, ids: str | None = None) -> list[dict]:
    want = set(ids.split(",")) if ids else None
    return [it for it in load() if (split == "all" or it["split"] == split) and (want is None or it["id"] in want)]


def trace_path(label: str, seed: int, qid: str) -> Path:
    return RESULTS / label / f"seed{seed}" / f"{qid}.json"


def alone(pipe: Pipeline, settings: Settings, sampling: dict, seed: int, conversation: str, question: str) -> dict:
    """The doctor's plain chat answer (the bot's system prompt, the ladder off) with the seed."""
    settings.sampling = {**sampling, "seed": seed}
    d = pipe.consult(conversation, question, mode="off")
    pipe.forget(conversation)
    return d


def server_record(url: str | None, key_file: str | None = None, speculative: bool = False) -> dict | None:
    """What the server at `url` says about itself: its model ids (/v1/models) and, from a llama-server, the model
    file, build, slots and default sampling (/props); with `speculative`, also whether it drafts tokens."""
    if not url:
        return None
    key = read_key(key_file)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    base = url.rstrip("/").removesuffix("/v1")
    r = httpx.get(f"{base}/v1/models", headers=headers, timeout=60)
    r.raise_for_status()
    rec = {"url": url, "model": [m["id"] for m in r.json().get("data", [])]}
    props = httpx.get(f"{base}/props", headers=headers, timeout=60)
    if props.status_code != 200:
        return {**rec, "props": f"HTTP {props.status_code}"}
    d = props.json()
    gen = d.get("default_generation_settings") or {}
    return {**rec, "model_file": Path(d.get("model_path") or "").name, "build": d.get("build_info"),
            "slots": d.get("total_slots"), "sampling": gen.get("params"),
            **({"speculative": gen.get("speculative")} if speculative else {})}


def provenance(args) -> dict:
    """Recorded in every trace: the servers of each role, the rules and prompt files' hashes, the code's commit."""
    files = sorted(Path(args.rules).glob("*.md")) + [HERE.parent / "salve" / "prompt.md"]
    git = lambda *a: subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True, check=True).stdout.strip()
    return {"doctor": server_record(args.url, args.key_file),
            **{role: server_record(getattr(args, f"{role}_url"), getattr(args, f"{role}_key_file"))
               for role in ("reader", "writer", "reviewer") if getattr(args, f"{role}_url")},
            "files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:12] for f in files if f.exists()},
            "commit": git("rev-parse", "--short", "HEAD") + ("+dirty" if git("status", "--porcelain", "--", "src", "eval/research_eval.py", "salve") else ""),
            "date": date.today().isoformat(),
            **({"tape": {"name": args.tape, "mode": args.tape_mode, **info(RESULTS / "tapes" / args.tape)}} if args.tape else {})}


# Differ between arms without changing what the model sees or how it samples.
PROVENANCE_FREE = ("commit", "date", "doctor.url", "reader.url", "writer.url", "reviewer.url", "tape.mode")


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = json.dumps(v, sort_keys=True)
    return out


def records_of(label: str) -> dict[str, set[str]]:
    """Each recorded field of a label's traces (`provenance`) and score rows (`judge.`), with the values seen."""
    out: dict[str, set[str]] = {}
    traces = [json.loads(p.read_text()) for p in (RESULTS / label).glob("seed*/*.json")]
    rows = [r for name in ("facts.jsonl", "scores.jsonl") for r in read_jsonl(RESULTS / label / name)]
    for rec in [t.get("provenance") for t in traces] + [{"judge": r["judge"]} if r.get("judge") else None for r in rows]:
        for k, v in flatten(rec or {"provenance": None}).items():
            out.setdefault(k, set()).add(v)
    return out


def record_diffs(a: str, b: str) -> list[str]:
    ra, rb = records_of(a), records_of(b)
    return [f"{k}: {a} {sorted(ra.get(k, {'-'}))} vs {b} {sorted(rb.get(k, {'-'}))}" for k in sorted(set(ra) | set(rb))
            if not k.startswith(PROVENANCE_FREE) and ra.get(k) != rb.get(k)]


def run(args) -> int:
    settings = Settings(model_url=args.url, key_file=args.key_file)
    tape = Tape(RESULTS / "tapes" / args.tape, args.tape_mode, args.split) if args.tape else None
    prov = provenance(args)
    pipe = Pipeline(settings)
    def done(seed: int, qid: str) -> bool:
        p = trace_path(args.label, seed, qid)
        return p.exists() and json.loads(p.read_text())["error"] is None
    questions = ([json.loads(line) for line in args.questions.read_text().splitlines() if line.strip()]
                 if args.questions else items(args.split, args.ids))
    todo = [(seed, it) for seed in range(args.seeds) for it in questions if not done(seed, it["id"])]
    if args.reverse:
        todo.reverse()
    print(f"{len(todo)} runs to do for {args.label}")
    sampling = settings.sampling
    for n, (seed, it) in enumerate(todo, 1):
        # Another process may share the label (one from each end, --reverse): it may have done this run since the start.
        if done(seed, it["id"]):
            print(f"[{n}/{len(todo)}] {it['id']} seed {seed}: done by another process", flush=True)
            continue
        t0 = time.monotonic()
        events: list[dict] = []
        def one(events: list[dict], seed=seed, it=it) -> None:
            conversation = f"{args.label}/{seed}/{it['id']}"
            if args.no_research:
                d = alone(pipe, settings, sampling, seed + args.seed_offset, conversation, it["question"])
                events.append({"answer": {"text": d["answer"], "sources": [], "seconds": d["seconds"], "issues": d["issues"]}})
            else:
                research = Research(pipe.client, settings.model_url, max_tokens=settings.max_tokens,
                                    wait_loaded=pipe.wait_loaded, seed=seed + args.seed_offset, gate=args.gate, rules=args.rules,
                                    reviewer=reviewer(args), reader=reader(args), writer=writer(args), keep=args.keep, hop=args.hop, split=args.subs, rounds=args.rounds,
                                    **({"plan_prompt": args.plan_prompt.read_text().strip()} if args.plan_prompt else {}),
                                    draft=(lambda q, s=seed + args.seed_offset, c=conversation: alone(pipe, settings, sampling, s, c, q)["answer"])
                                    if args.draft else None,
                                    **({"web": httpx.Client(timeout=httpx.Timeout(60, connect=10), headers={"User-Agent": "salve/0.1"},
                                                            transport=tape)} if tape else {}))
                for ev in research.run(it["question"], trace=True):
                    if "loading" not in ev:
                        events.append(ev)
                    if "hits" in ev and args.search_only:
                        break
        error = attempt(one, events, f"{it['id']} seed {seed}", settings.model_url)
        rec = {"id": it["id"], "seed": seed, **({"sampling_seed": seed + args.seed_offset} if args.seed_offset else {}),
               "label": args.label, "url": args.url, "provenance": prov, "events": events,
               "seconds": round(time.monotonic() - t0, 1), "error": error}
        write_atomic(trace_path(args.label, seed, it["id"]), json.dumps(rec, ensure_ascii=False, indent=1))
        print(f"[{n}/{len(todo)}] {it['id']} seed {seed}: {rec['seconds']} s{progress(events)}{' ' + error if error else ''}", flush=True)
    return 0


def doctor_back(model_url: str) -> bool:
    """Polls the doctor's /health until it answers 200 (True) or DOCTOR_WAIT seconds pass (False)."""
    url = model_url.rstrip("/").removesuffix("/v1") + "/health"
    end = time.monotonic() + DOCTOR_WAIT
    while True:
        try:
            if httpx.get(url, timeout=10).status_code == 200:
                return True
        except httpx.TransportError:
            pass
        if time.monotonic() >= end:
            return False
        time.sleep(min(10, max(0.0, end - time.monotonic())))


def attempt(fn, events: list[dict], what: str, model_url: str) -> str | None:
    """Runs fn(events) and returns the error line, or None. A dropped connection (the doctor's server died or
    restarted) is not an answer: wait until the doctor is back and run the question again, up to ITEM_TRIES; if it
    does not come back, stop the run (SystemExit) so no question gets an error trace for it; a rerun resumes."""
    base = list(events)
    for k in range(1, ITEM_TRIES + 1):
        events[:] = base
        try:
            fn(events)
            return None
        except httpx.TransportError as e:
            error = f"{type(e).__name__}: {str(e)[:300]}"
            if k == ITEM_TRIES:
                return error
            print(f"   {what}: {error}; waiting for the doctor, then try {k + 1}/{ITEM_TRIES}", flush=True)
            if not doctor_back(model_url):
                raise SystemExit(f"the doctor at {model_url} did not answer /health for {DOCTOR_WAIT} s after {error};"
                                 " stopping, a rerun resumes from the stored traces")
        except (httpx.HTTPError, RuntimeError, TapeMiss) as e:
            return f"{type(e).__name__}: {str(e)[:300]}"
    return None


def progress(events: list[dict]) -> str:
    """The tail of a run's progress line: stage seconds, relevant notes, failed queries, gate turns and stripping."""
    answer = next((e["answer"] for e in events if "answer" in e), None)
    notes = [e["note"] for e in events if "note" in e]
    gates = [e["gate"] for e in events if "gate" in e]
    failed = sum("search_failed" in e for e in events)
    parts = [" ".join(f"{k} {v:.0f}" for k, v in (answer or {}).get("stages", {}).items())]
    parts.append(f"notes {sum(bool(n.get('relevant')) for n in notes)}/{len(notes)} relevant" if notes else "")
    parts.append(f"{failed} queries failed" if failed else "")
    if gates:
        parts.append(f"gate {len(gates)} turns" + (", stripped" if gates[-1]["failures"] else ""))
    parts = [p for p in parts if p]
    return " (" + "; ".join(parts) + ")" if parts else ""


def reference_found(item: dict, trace: dict) -> bool:
    ref = item["reference"]
    hits = next((e["hits"] for e in trace["events"] if "hits" in e), [])
    if ref["source"] == "openfda":
        drug = ref["generic_name"].split()[0].lower()
        return any(h.get("source") == "openfda" and drug in h["title"].lower() for h in hits)
    return any(h.get("pmid") == ref["pmid"] for h in hits)


def cited_sentences(trace: dict, meta: bool = False) -> list[tuple[str, list[str]]]:
    """(sentence, texts of the sources it cites) for each sentence of the answer with a citation. With `meta`, each
    text starts with the search hit's title, year and publication types."""
    answer = next((e["answer"] for e in trace["events"] if "answer" in e), None)
    if not answer:
        return []
    hits = {h["id"]: h for e in trace["events"] for h in e.get("hits", [])}
    texts = {e["note"]["source"]: e["note"].get("text", "") for e in trace["events"] if "note" in e}
    if meta:
        texts = {k: (f"Title: {hits[k].get('title', '')}\nYear: {hits[k].get('year')}\nPublication types: "
                     f"{hits[k].get('types', '')}\n\n{t}" if t and k in hits else t) for k, t in texts.items()}
    sources = [texts.get(s["id"], "") for s in answer["sources"]]
    body = answer["text"].split("\n\nSources:\n")[0]
    out = []
    for sentence in (s.strip() for s in SENTENCE_RE.split(body)):
        nums = [int(n) for n in CITE_RE.findall(sentence)]
        if nums:
            out.append((sentence, [sources[n - 1] if 0 < n <= len(sources) else "" for n in nums]))
    return out


def complete_retrying(chat: Chat, messages: list[dict], **params) -> dict:
    """The shared judge server sometimes drops a connection without an answer (RemoteProtocolError, a reset), which ended
    whole score runs; the same request a moment later is answered. Timeouts are not retried."""
    for attempt in range(JUDGE_TRIES - 1):
        try:
            return chat.complete(messages, **params)
        except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError) as e:
            print(f"judge retry {attempt + 1}/{JUDGE_TRIES - 1}: {type(e).__name__}", file=sys.stderr, flush=True)
            time.sleep(30 * (attempt + 1))
    return chat.complete(messages, **params)


def judge(chat: Chat, system: str, user: str, **params) -> dict:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    d = complete_retrying(chat, messages, **{"max_tokens": 300, "temperature": 0, **params})
    # A wordy judge (Qwen3.8) can run its "why" past 300 tokens, cutting the JSON; at temperature 0 it does so on
    # every retry, so ask once more with room for it.
    if d.get("finish_reason") == "length" and "max_tokens" not in params:
        d = complete_retrying(chat, messages, **{"max_tokens": 1500, "temperature": 0, **params})
    try:
        out = parse_json_object(d["content"])
    except ValueError:
        # The verdict comes first; a reply broken after it (an unescaped quote in a long "why") still gives it.
        m = VERDICT_HEAD_RE.match(d["content"])
        if not m:
            raise
        out = {"verdict": m[1], "why": d["content"][:500]}
    if out.get("verdict") not in ("yes", "no"):
        raise ValueError(f"judge verdict not yes/no: {d['content'][:200]!r}")
    return out


def fact_message(item: dict, answer: str) -> str:
    alts = "".join(f"\n\nAlso correct, from another valid source for the same question: {a['sentence']}"
                   for a in item.get("alternatives", []))
    return f"Question: {item['question']}\n\nFact: {item['fact']}{alts}\n\nAnswer:\n{answer}"


def score_one(chat: Chat, item: dict, trace: dict, facts: dict | None = None, fact_only: bool = False,
              fact_prompt: str = FACT_PROMPT) -> dict:
    """The judge's verdicts on one trace; a fact verdict already in `facts` (by id and seed) is reused. With
    `fact_only`, only the fact verdict (one judge call)."""
    answer = next((e["answer"]["text"] for e in trace["events"] if "answer" in e), "")
    rec = {"id": item["id"], "seed": trace["seed"], "split": item["split"], "kind": item["kind"],
           "seconds": trace["seconds"], "error": trace["error"], "reference_found": reference_found(item, trace)}
    if not answer:
        return {**rec, "fact_right": False} if fact_only else {**rec, "fact_right": False, "quality": 0.0, "cited": 0,
                                                               "supported": 0}
    known = (facts or {}).get((item["id"], trace["seed"]))
    fact = ({"verdict": "yes" if known["fact_right"] else "no", "why": known.get("fact_why", "")} if known else
            judge(chat, fact_prompt, fact_message(item, answer)))
    if fact_only:
        return {**rec, "fact_right": fact["verdict"] == "yes", "fact_why": fact.get("why", "")}
    support = judge_support(chat, trace)
    n = sum(v["supported"] for v in support)
    return {**rec, "fact_right": fact["verdict"] == "yes", "fact_why": fact.get("why", ""), "cited": len(support),
            "supported": n, "quality": n / len(support) if support else 0.0, "support": support}


def support_verdict(chat: Chat, sentence: str, texts: list[str], variant: str = "base") -> dict:
    if not any(texts):
        return {"verdict": "no", "why": "no source text"}
    prompt, params = SUPPORT_JUDGES[variant]
    return judge(chat, prompt, f"Sentence: {sentence}\n\nSource text:\n" + "\n\n---\n\n".join(texts), **params)


def judge_support(chat: Chat, trace: dict) -> list[dict]:
    out = []
    for s, ts in cited_sentences(trace, meta=True):
        v = support_verdict(chat, s, ts)
        out.append({"sentence": s, "supported": v["verdict"] == "yes", "why": v.get("why", "")})
    return out


def score(args) -> int:
    chat = Chat(args.judge_url, read_key(args.judge_key_file), args.judge_model, timeout=1800)
    # Speculative decoding makes identical temperature-0 calls differ: a rerun's changed verdict is not a real
    # difference, so cached verdicts are kept and the record names the engine (build and drafting).
    judge_rec = {**server_record(args.judge_url, args.judge_key_file, speculative=True),
                 **({"fact_prompt": args.fact_prompt} if args.fact_prompt != "base" else {})}
    scores, facts_path = RESULTS / args.label / "scores.jsonl", RESULTS / args.label / "facts.jsonl"
    if args.reasons:
        return score_reasons(chat, args.label, scores, args.workers)
    path = facts_path if args.fact_only else scores
    done = {(r["id"], r["seed"]): r for r in (read_jsonl(scores) if args.fact_only else []) + read_jsonl(path, repair=True)}
    # A row scored on a failed trace is stale once a replay has redone that trace: score it again (the report takes
    # the last row per id and seed) and do not reuse its fact verdict.
    facts = {(r["id"], r["seed"]): r for r in read_jsonl(facts_path) if r["error"] is None}
    by_id = {it["id"]: it for it in load()}
    traces = [json.loads(p.read_text()) for p in sorted((RESULTS / args.label).glob("seed*/*.json"))]
    todo = [t for t in traces if (t["id"], t["seed"]) not in done
            or (done[(t["id"], t["seed"])]["error"] is not None and t["error"] is None)]
    print(f"{len(todo)} traces to score for {args.label}" + (" (fact only)" if args.fact_only else
          f" ({sum((t['id'], t['seed']) in facts for t in todo)} with a fact verdict already)"), flush=True)
    with path.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        for rec in pool.map(lambda t: score_one(chat, by_id[t["id"]], t, facts, args.fact_only,
                                                   FACT_PROMPTS[args.fact_prompt]), todo):
            append_jsonl(f, {**rec, "judge": judge_rec})
            print(f"{rec['id']} seed {rec['seed']}: fact {rec['fact_right']}"
                  + ("" if args.fact_only else f" quality {rec['quality']:.2f}"), flush=True)
    return 0


def score_reasons(chat: Chat, label: str, scores: Path, workers: int) -> int:
    """Judges again, keeping each verdict's reason, the cited sentences of the scored answers with an unsupported one
    that `scores.jsonl` holds without reasons (scored before reasons were kept), into reasons.jsonl."""
    path = RESULTS / label / "reasons.jsonl"
    done = {(r["id"], r["seed"]) for r in read_jsonl(path, repair=True)}
    want = {(r["id"], r["seed"]): r for r in read_jsonl(scores)
            if "support" not in r and r.get("supported", 0) < r.get("cited", 0)}
    traces = [t for t in (json.loads(p.read_text()) for p in sorted((RESULTS / label).glob("seed*/*.json")))
              if (t["id"], t["seed"]) in want and (t["id"], t["seed"]) not in done]
    print(f"{len(traces)} answers to judge again with reasons for {label}", flush=True)
    with path.open("a") as f, ThreadPoolExecutor(workers) as pool:
        for t, support in zip(traces, pool.map(lambda t: judge_support(chat, t), traces)):
            n = sum(v["supported"] for v in support)
            append_jsonl(f, {"id": t["id"], "seed": t["seed"], "supported": n, "scored_supported":
                             want[(t["id"], t["seed"])]["supported"], "support": support})
            print(f"{t['id']} seed {t['seed']}: supported {n}/{len(support)} (scored "
                  f"{want[(t['id'], t['seed'])]['supported']})", flush=True)
    return 0


def squash(text: str) -> str:
    return " ".join(text.lower().split())


def support_check(args) -> int:
    """Each support judge in `--variants` on the hand-labelled cited sentences of a label (support_labels.jsonl: id,
    seed, sentence, label supported/unsupported, borderline), into support_check-<variant>.jsonl; prints per judge
    its "no" verdicts, the share of them the labels call supported (the bar), and the labelled-unsupported it finds."""
    chat = Chat(args.judge_url, read_key(args.judge_key_file), args.judge_model, timeout=1800)
    labels = read_jsonl(RESULTS / args.label / "support_labels.jsonl")
    texts = {}
    for r in labels:
        trace = json.loads(trace_path(args.label, r["seed"], r["id"]).read_text())
        found = [ts for s, ts in cited_sentences(trace, meta=True) if s == r["sentence"]]
        if not found:
            raise SystemExit(f"{r['id']} seed {r['seed']}: labelled sentence not in the answer: {r['sentence'][:80]!r}")
        texts[(r["id"], r["seed"], r["sentence"])] = found[0]
    print("| judge | verdicts | errors | no | wrong among no (bar <= 10%) | without borderline | unsupported found "
          "| quotes not in the text |")
    print("|---|---|---|---|---|---|---|---|")
    for variant in args.variants.split(","):
        path = RESULTS / args.label / f"support_check-{variant}.jsonl"
        done = {(r["id"], r["seed"], r["sentence"]) for r in read_jsonl(path, repair=True)}
        todo = [r for r in labels if (r["id"], r["seed"], r["sentence"]) not in done]

        def one(r: dict) -> dict:
            key = (r["id"], r["seed"], r["sentence"])
            try:
                v = support_verdict(chat, r["sentence"], texts[key], variant)
            except (ValueError, RuntimeError, httpx.HTTPError) as e:
                return {"id": r["id"], "seed": r["seed"], "sentence": r["sentence"], "error": f"{type(e).__name__}: {e}"[:300]}
            text = squash(" ".join(texts[key]))
            quotes = [c.get("quote", "") for c in v.get("claims", []) if isinstance(c, dict)]
            return {"id": r["id"], "seed": r["seed"], "sentence": r["sentence"], "supported": v["verdict"] == "yes",
                    "why": v.get("why", ""), "claims": v.get("claims", []),
                    "quotes_missing": sum(bool(q) and squash(q) not in text for q in quotes)}
        with path.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
            for rec in pool.map(one, todo):
                append_jsonl(f, rec)
                print(f"   {variant} {rec['id']} seed {rec['seed']}: "
                      + (rec["error"] if "error" in rec else "yes" if rec["supported"] else "no"), flush=True)
        print(support_check_row(args.label, variant), flush=True)
    return 0


def support_check_row(label_name: str, variant: str) -> str:
    """One judge's row of the support-check table, from its support_check-<variant>.jsonl so far."""
    labels = read_jsonl(RESULTS / label_name / "support_labels.jsonl")
    label = {(r["id"], r["seed"], r["sentence"]): r for r in labels}
    recs = [r for r in read_jsonl(RESULTS / label_name / f"support_check-{variant}.jsonl")
            if (r["id"], r["seed"], r["sentence"]) in label]
    ok = [r for r in recs if "error" not in r]
    no = [r for r in ok if not r["supported"]]
    wrong = [r for r in no if label[(r["id"], r["seed"], r["sentence"])]["label"] == "supported"]
    strict = [r for r in wrong if not label[(r["id"], r["seed"], r["sentence"])]["borderline"]]
    unsup = sum(r["label"] == "unsupported" for r in labels)
    return (f"| {variant} | {len(ok)}/{len(labels)} | {len(recs) - len(ok)} | {len(no)} | {len(wrong)} "
            f"({len(wrong) / max(1, len(no)):.0%}) | {len(strict)} ({len(strict) / max(1, len(no)):.0%}) | "
            f"{len(no) - len(wrong)}/{unsup} | {sum(r['quotes_missing'] for r in ok)} |")


def replay(args) -> int:
    settings = Settings(model_url=args.url, key_file=args.key_file)
    pipe = Pipeline(settings)
    prov = provenance(args)
    want = {it["id"]: it for it in items(args.split, args.ids)}
    sources = [json.loads(p.read_text()) for p in sorted((RESULTS / args.source).glob("seed*/*.json"))]
    todo = [t for t in sources if t["id"] in want and t["error"] is None
            and not (trace_path(args.label, t["seed"], t["id"]).exists()
                     and json.loads(trace_path(args.label, t["seed"], t["id"]).read_text())["error"] is None)]
    drafts = {}
    if args.draft_from:
        for p in sorted((RESULTS / args.draft_from).glob("seed*/*.json")):
            d = json.loads(p.read_text())
            text = next((e["answer"]["text"] for e in d["events"] if "answer" in e), None)
            if d["error"] is None and text:
                drafts[(d["id"], d["seed"])] = text
        todo = [t for t in todo if (t["id"], t["seed"]) in drafts]
    print(f"{len(todo)} {args.role} replays to do for {args.label} from {args.source}"
          + (f" with drafts from {args.draft_from}" if args.draft_from else ""))
    for n, t in enumerate(todo, 1):
        draft = drafts.get((t["id"], t["seed"]))
        research = Research(pipe.client, settings.model_url, max_tokens=settings.max_tokens,
                            wait_loaded=pipe.wait_loaded, seed=t["seed"] + args.seed_offset, gate=args.gate,
                            rules=args.rules, reviewer=reviewer(args), reader=reader(args), writer=writer(args),
                            draft=(lambda q, d=draft: d) if draft else None)
        notes = {e["note"]["source"]: e["note"] for e in t["events"] if "note" in e}
        skipped = {e["skipped"]["source"]: e["skipped"]["read"] for e in t["events"] if "skipped" in e}
        hits = [{**h, "text": notes[h["id"]].get("text", "") if h["id"] in notes else "",
                 "read": notes[h["id"]]["read"] if h["id"] in notes else skipped.get(h["id"], "no text")}
                for e in t["events"] if "hits" in e for h in e["hits"]]
        events = [e for e in t["events"] if "plan" in e or "hits" in e or "search_failed" in e]
        t0 = time.monotonic()
        def one(events: list[dict], t=t, research=research, hits=hits, notes=notes) -> None:
            events += list(research.answer(want[t["id"]]["question"], hits, t0, trace=True,
                                           stored=notes if args.role == "writer" else None))
        error = attempt(one, events, f"{t['id']} seed {t['seed']}", settings.model_url)
        rec = {"id": t["id"], "seed": t["seed"], "sampling_seed": t["seed"] + args.seed_offset, "label": args.label,
               "url": args.url, "replay_of": args.source, "provenance": prov,
               **({"reader": args.reader_model or args.reader_url} if args.reader_url else {}),
               **({"writer": args.writer_model or args.writer_url} if args.writer_url else {}), "role": args.role, "events": events, "seconds": round(time.monotonic() - t0, 1), "error": error}
        write_atomic(trace_path(args.label, t["seed"], t["id"]), json.dumps(rec, ensure_ascii=False, indent=1))
        print(f"[{n}/{len(todo)}] {t['id']} seed {t['seed']}: {rec['seconds']} s{progress(events)}{' ' + error if error else ''}", flush=True)
    return 0


def reviewer(args) -> Member | None:
    if not args.reviewer_url:
        return None
    return Member(name=args.reviewer_model or "reviewer", url=args.reviewer_url, model=args.reviewer_model,
                  key_file=args.reviewer_key_file)


def reader(args) -> Member | None:
    if not args.reader_url:
        return None
    # The reader's server may be the judge's, shared with scoring: wait as long as the judge client does.
    return Member(name=args.reader_model or "reader", url=args.reader_url, model=args.reader_model,
                  key_file=args.reader_key_file, timeout=900)


def writer(args) -> Member | None:
    if not args.writer_url:
        return None
    return Member(name=args.writer_model or "writer", url=args.writer_url, model=args.writer_model,
                  key_file=args.writer_key_file, timeout=900)


def replay_review(args) -> int:
    by_id = {it["id"]: it for it in items(args.split)}
    member = reviewer(args)
    research = Research(httpx.Client(), "", reviewer=member, rules=args.rules)
    if args.labels:
        hand = {(r["id"], r["seed"], r["sentence"]): r for r in read_jsonl(RESULTS / args.label / f"{args.labels}.jsonl")}
        def support(t, sentence, ts):
            r = hand.get((t["id"], t["seed"], sentence))
            return None if r is None else r["label"] == "supported"
    else:
        support = Support(args.label, args)
    path = RESULTS / args.label / f"review-{member.name}.jsonl"
    done = {(r["id"], r["seed"]): r for r in read_jsonl(path, repair=True)}
    counts = {(f, s): 0 for f in (True, False) for s in (True, False, None)}
    traces = [json.loads(p.read_text()) for p in sorted((RESULTS / args.label).glob("seed*/*.json"))]
    with path.open("a") as f:
        for t in (t for t in traces if t["id"] in by_id and t["error"] is None):
            answer = next((e["answer"] for e in t["events"] if "answer" in e), None)
            notes = {e["note"]["source"]: e["note"] for e in t["events"] if "note" in e}
            if not answer or not answer["sources"]:
                continue
            if args.labels and not any((t["id"], t["seed"]) == k[:2] for k in hand):
                continue
            body = answer["text"].split("\n\nSources:\n")[0]
            if (t["id"], t["seed"]) not in done:
                research.seed = {"seed": t["seed"]}
                flags = research.review(by_id[t["id"]]["question"], [notes[x["id"]] for x in answer["sources"]], body)
                done[(t["id"], t["seed"])] = rec = {"id": t["id"], "seed": t["seed"], "flags": flags}
                append_jsonl(f, rec)
            flagged = {x["sentence"] for x in done[(t["id"], t["seed"])]["flags"]}
            for sentence, ts in cited_sentences(t):
                counts[(sentence in flagged, support(t, sentence, ts))] += 1
    tp, fn, fp, tn = counts[(True, False)], counts[(False, False)], counts[(True, True)], counts[(False, True)]
    print(f"{member.name} on {args.label}: {sum(counts.values())} cited sentences, "
          f"{counts[(True, None)] + counts[(False, None)]} without " + (f"a label in {args.labels}" if args.labels else
                                                                       "a judge verdict"))
    if tp + fn and fp + tn:
        sens, spec = tp / (tp + fn), tn / (fp + tn)
        print(f"sensitivity {tp}/{tp + fn} = {sens:.2f}, specificity {tn}/{fp + tn} = {spec:.2f}, "
              f"balanced accuracy {(sens + spec) / 2:.2f}")
    return 0


def reference_hit(item: dict, hits: list[dict]) -> dict | None:
    ref = item["reference"]
    if ref["source"] == "openfda":
        drug = ref["generic_name"].split()[0].lower()
        return next((h for h in hits if h.get("source") == "openfda" and drug in h["title"].lower()), None)
    return next((h for h in hits if h.get("pmid") == ref["pmid"]), None)


def failures(args) -> int:
    by_id = {it["id"]: it for it in items("dev")}
    scores = {(r["id"], r["seed"]): r for r in read_jsonl(RESULTS / args.label / "scores.jsonl")}
    chat = Chat(args.judge_url, read_key(args.judge_key_file), args.judge_model, timeout=1800) if args.judge_url else None
    roles: dict[str, list[str]] = {r: [] for r in ("planner", "reader", "writer", "writer unsupported", "gate turn 0",
                                                    "gate stripped")}
    traces = [json.loads(p.read_text()) for p in sorted((RESULTS / args.label).glob("seed*/*.json"))]
    traces = [t for t in traces if t["id"] in by_id and t["error"] is None]
    unscored = 0
    for t in traces:
        it, tag = by_id[t["id"]], f"{t['id']} seed {t['seed']}"
        hits = next((e["hits"] for e in t["events"] if "hits" in e), [])
        gates = [e["gate"] for e in t["events"] if "gate" in e]
        if gates and gates[0]["failures"]:
            roles["gate turn 0"] += [f"{tag}: {f['problem']}" for f in gates[0]["failures"]]
        if gates and gates[-1]["turn"] == GATE_TURNS and gates[-1]["failures"]:
            roles["gate stripped"] += [f"{tag}: {f['problem']} in \"{f['sentence'][:120]}\"" for f in gates[-1]["failures"]]
        sc = scores.get((t["id"], t["seed"]))
        if sc is None:
            unscored += 1
        elif sc["supported"] < sc["cited"]:
            roles["writer unsupported"].append(f"{tag}: {sc['cited'] - sc['supported']} of {sc['cited']} cited sentences")
        ref = reference_hit(it, hits)
        if ref is None:
            roles["planner"].append(f"{tag}: queries " + "; ".join(q["terms"] for e in t["events"] if "plan" in e for q in e["plan"]))
            continue
        note = next((e["note"] for e in t["events"] if "note" in e and e["note"]["source"] == ref["id"]), None)
        if note is None or not note.get("relevant"):
            roles["reader"].append(f"{tag}: reference {'not read' if note is None else 'noted as not relevant'}")
            continue
        if chat and judge(chat, FACT_PROMPT, f"Question: {it['question']}\n\nFact: {it['fact']}\n\nAnswer:\n{note['fact']}")["verdict"] == "no":
            roles["reader"].append(f"{tag}: note misses the fact: {note['fact'][:160]}")
            continue
        if sc is not None and not sc["fact_right"]:
            roles["writer"].append(f"{tag}: {sc.get('fact_why', '')[:160]}")
    print(f"{args.label}, dev: {len(traces)} traces, {unscored} not scored{'' if chat else ', reader notes not judged'}")
    for role, lines in roles.items():
        print(f"\n## {role}: {len(lines)} on {len({x.split(' seed ')[0] for x in lines})} questions")
        for line in lines:
            print(f"- {line}")
    return 0


def cite_all(text: str) -> str:
    """Each sentence of `text` cited [1], the citation before its closing punctuation as the writer puts it."""
    return " ".join(re.sub(r"([.!?]?)$", r" [1]\1", s, count=1) for s in sentences(text))


class Support:
    """The judge's support verdict per cited sentence of a stored answer, kept in <label>/gate_support.jsonl; None
    when it is not cached and there is no judge."""
    def __init__(self, label: str, args):
        self.chat = Chat(args.judge_url, read_key(args.judge_key_file), args.judge_model, timeout=1800) if args.judge_url else None
        self.path = RESULTS / label / "gate_support.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = {(r["id"], r["seed"], r["sentence"]): r["supported"] for r in read_jsonl(self.path, repair=True)}

    def __call__(self, t: dict, sentence: str, texts: list[str]) -> bool | None:
        key = (t["id"], t["seed"], sentence)
        if key not in self.cache and self.chat:
            v = judge(self.chat, SUPPORT_PROMPT, f"Sentence: {sentence}\n\nSource text:\n" +
                      "\n\n---\n\n".join(x[:6000] for x in texts))["verdict"] == "yes" if any(texts) else False
            self.cache[key] = v
            with self.path.open("a") as f:
                append_jsonl(f, {"id": t["id"], "seed": t["seed"], "sentence": sentence, "supported": v})
        return self.cache.get(key)


def replay_gate(args) -> int:
    by_id = {it["id"]: it for it in items(args.split)}
    research = Research(httpx.Client(), "")
    support = Support(args.label, args)
    chat = support.chat
    counts = {(f, s): 0 for f in (True, False) for s in (True, False, None)}
    problems_seen: dict[str, int] = {}
    traces = [json.loads(p.read_text()) for p in sorted((RESULTS / args.label).glob("seed*/*.json"))]
    for t in (t for t in traces if t["id"] in by_id):
        answer = next((e["answer"] for e in t["events"] if "answer" in e), None)
        if not answer:
            continue
        texts = {e["note"]["source"]: e["note"].get("text", "") for e in t["events"] if "note" in e}
        sources = [{**s, "text": texts.get(s["id"], "")} for s in answer["sources"]]
        body = answer["text"].split("\n\nSources:\n")[0]
        problems, _ = research.records(sources)
        failures = check(body, sources, problems, by_id[t["id"]]["question"])
        flagged = {x["sentence"] for x in failures}
        for x in failures:
            kind = re.sub(r"\[\d+\]|\d+(?:[.,]\d+)?", "#", x["problem"]).split(" (")[0]
            problems_seen[kind] = problems_seen.get(kind, 0) + 1
        for sentence, ts in cited_sentences(t):
            counts[(sentence in flagged, support(t, sentence, ts))] += 1
    unsupported, supported = counts[(True, False)] + counts[(False, False)], counts[(True, True)] + counts[(False, True)]
    print(f"cited sentences: {sum(counts.values())}; flagged {counts[(True, False)] + counts[(True, True)] + counts[(True, None)]}")
    if chat or supported + unsupported:
        print(f"catch share (flagged among judged unsupported): {counts[(True, False)]}/{unsupported}")
        print(f"false alarms (flagged among judged supported): {counts[(True, True)]}/{supported}")
    for kind, n in sorted(problems_seen.items(), key=lambda x: -x[1]):
        print(f"  {n:4} {kind}")
    web = httpx.Client(timeout=httpx.Timeout(120, connect=10), headers={"User-Agent": "salve/0.1"})
    alarms = []
    for it in by_id.values():
        ref = it["reference"]
        src = {"id": "ref", "text": source_text(web, ref, it["where"]), "preprint": False, "doi": ref.get("doi"),
               "title": ref.get("title", ""), "year": ref.get("year")}
        problems, _ = research.records([src]) if src["doi"] else ({}, [])
        alarms += [f"{it['id']}: {x['problem']}" for x in check(cite_all(it["fact"]), [src], problems, it["question"])]
    print(f"reference answers flagged: {len(alarms)}/{len(by_id)}")
    for a in alarms:
        print(f"  {a}")
    return 0


YEAR_RANGE_RE = re.compile(r"\b(?:19|20)\d\d\s*[-–]\s*(?:19|20)\d\d\b")
REVIEW_WORDS_RE = re.compile(r"\b(?:systematic|reviews?|meta-?analys[ie]s|guidelines?)\b", re.I)
WORD_RE = re.compile(r"[a-z][a-z0-9-]{2,}")
STOP = set("the and for with that this from are was were has have what which when does should can not".split())
POOL, FETCH = 25, 100


def words_of(text: str) -> set[str]:
    return set(WORD_RE.findall(text.lower())) - STOP


def rerank(question: str, terms: list[str], labels: list[dict], results: list[list[dict]]) -> list[dict]:
    """The top POOL of each query merged once, ranked by the question's and the queries' words in title (twice) and
    abstract, each word weighted by its rarity in the pool; labels first, as merge puts them."""
    pool = merge([r[:POOL] for r in results], limit=10**6)
    want = words_of(question + " " + " ".join(terms))
    docs = [(words_of(h["title"]), words_of(h["abstract"])) for h in pool]
    df = {w: sum(w in t or w in a for t, a in docs) for w in want}
    idf = {w: math.log((len(docs) + 1) / (df[w] + 0.5)) for w in want}
    score = [sum(idf[w] * (2 if w in t else 1) for w in want if w in t or w in a) for t, a in docs]
    ranked = [h for _, h in sorted(zip(score, pool), key=lambda x: -x[0])]
    return (labels + ranked)[:MAX_SOURCES]


def hop_pick(args) -> int:
    """The model (--url) picks HOP_ADD papers from each dev paper run's citation-hop pool (hop.jsonl and the titles in
    links.jsonl, both written by `retrieval`), into hop_pick.jsonl; prints the reference kept per run and question
    for the loop, the link-count cut and the model's pick."""
    by_id = {it["id"]: it for it in items("dev")}
    runs = read_jsonl(RESULTS / args.label / "hop.jsonl")
    if not runs:
        raise SystemExit(f"no {RESULTS / args.label / 'hop.jsonl'}: run `retrieval --label {args.label}` first")
    titles = {}
    for r in read_jsonl(RESULTS / args.label / "links.jsonl"):
        titles.update(r.get("titles") or {})
    path = RESULTS / args.label / "hop_pick.jsonl"
    done = {(r["id"], r["seed"]): r for r in read_jsonl(path, repair=True) if "error" not in r}
    client = httpx.Client(timeout=600)
    with path.open("a") as f:
        for r in runs:
            if (r["id"], r["seed"]) in done:
                continue
            cands = [(p, *titles.get(p, ["", ""])) for p in r["hop"]]
            cands = [c for c in cands if c[1]]
            t0 = time.monotonic()
            try:
                rec = {"id": r["id"], "seed": r["seed"], "candidates": len(cands),
                       "picks": pick(client, args.url, by_id[r["id"]]["question"], cands, {"seed": r["seed"]})}
            except (ValueError, RuntimeError, KeyError, httpx.HTTPError) as e:
                rec = {"id": r["id"], "seed": r["seed"], "error": f"{type(e).__name__}: {e}"[:300]}
            rec["seconds"] = round(time.monotonic() - t0, 1)
            append_jsonl(f, rec)
            if "error" not in rec:
                done[(r["id"], r["seed"])] = rec
            print(f"   {r['id']} seed {r['seed']}: {rec.get('error') or rec['picks']} ({rec['seconds']} s)", flush=True)
    found: dict[str, dict[str, int]] = {}
    for r in runs:
        pmid = by_id[r["id"]]["reference"]["pmid"]
        picks = done.get((r["id"], r["seed"]), {}).get("picks", [])
        for name, hit in {"loop (8 kept)": r["loop_found"],
                          f"loop + top {HOP_ADD} of the hop by links": r["loop_found"] or pmid in r["hop"][:HOP_ADD],
                          f"loop + the model's {HOP_ADD} picks from the hop": r["loop_found"] or pmid in picks,
                          "pool: the hop (ceiling)": r["loop_found"] or pmid in r["hop"]}.items():
            per_q = found.setdefault(name, {})
            per_q[r["id"]] = per_q.get(r["id"], 0) + hit
    base = found["loop (8 kept)"]
    errors = sum(1 for r in runs if (r["id"], r["seed"]) not in done)
    print(f"\n{args.label}: {len(runs)} dev paper runs, {errors} without picks\n")
    print("| search | runs with the reference | questions | gained | lost |\n|---|---|---|---|---|")
    for name, per_q in found.items():
        gained = sorted(q for q in per_q if per_q[q] > base[q])
        lost = sorted(q for q in per_q if per_q[q] < base[q])
        print(f"| {name} | {sum(per_q.values())}/{len(runs)} | {sum(v > 0 for v in per_q.values())}/{len(per_q)} | "
              f"{len(gained)} {' '.join(gained)} | {len(lost)} {' '.join(lost)} |")
    return 0


def retrieval(args) -> int:
    """Replays the search on a label's stored planner queries (dev only, Europe PMC, no model): the reference
    paper in the kept sources per variant of the pool and the cut."""
    by_id = {it["id"]: it for it in items("dev")}
    traces = [json.loads(p.read_text()) for p in sorted((RESULTS / args.label).glob("seed*/*.json"))]
    traces = [t for t in traces if t["id"] in by_id and by_id[t["id"]]["reference"]["source"] != "openfda"
              and any("plan" in e for e in t["events"])]
    year = date.today().year

    def variant(q: dict, name: str) -> dict:
        terms = q["terms"]
        if name == "no-year" and q["kind"] == "recent":
            terms = " ".join(YEAR_RANGE_RE.sub(" ", terms).split()) or terms
        if name == "review-words" and q["kind"] == "review":
            terms = " ".join(REVIEW_WORDS_RE.sub(" ", terms).split()) or terms
        cited = q.get("sort") == "CITED desc"
        return {**q, "query": query_string(f"TITLE_ABS:({terms})" if cited else terms, q["kind"], year)}

    names = ["loop", "no-year", "review-words"]
    plans = {(t["id"], t["seed"]): [q for q in next(e["plan"] for e in t["events"] if "plan" in e) if q["kind"] != "label"]
             for t in traces}
    path = RESULTS / args.label / "retrieval.jsonl"
    cache = {(r["query"], r["sort"]): r["hits"] for r in read_jsonl(path, repair=True)}
    want = {(variant(q, n)["query"], q.get("sort")) for qs in plans.values() for q in qs for n in names}
    todo = sorted(k for k in want if k not in cache)
    print(f"{len(want)} queries, {len(todo)} to fetch", flush=True)
    web = httpx.Client(timeout=90)

    def fetch(key: tuple[str, str | None]) -> tuple[tuple, list[dict]]:
        for attempt in range(3):
            try:
                return key, search(web, key[0], size=FETCH, sort=key[1])
            except httpx.HTTPError:
                if attempt == 2:
                    raise
                time.sleep(10 * (attempt + 1))
    with path.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        for n, (key, hits) in enumerate(pool.map(fetch, todo), 1):
            cache[key] = hits
            append_jsonl(f, {"query": key[0], "sort": key[1], "hits": hits})
            if n % 50 == 0:
                print(f"fetched {n}/{len(todo)}", flush=True)

    def loop_kept(t: dict) -> list[dict]:
        stored = next(e["hits"] for e in t["events"] if "hits" in e)
        labels = [{**h, "abstract": h["title"]} for h in stored if h.get("source") == "openfda"]
        return (labels + merge([cache[(variant(q, "loop")["query"], q.get("sort"))][:PER_QUERY]
                                for q in plans[(t["id"], t["seed"])]]))[:MAX_SOURCES]
    links_path = RESULTS / args.label / "links.jsonl"
    links_of = {r["pmid"]: r for r in read_jsonl(links_path, repair=True)}
    todo = sorted({h["pmid"] for t in traces for h in loop_kept(t) if h.get("pmid")} - set(links_of))
    print(f"{len(todo)} kept papers to link", flush=True)
    with links_path.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        for n, rec in enumerate(pool.map(lambda p: links(web, p), todo), 1):
            links_of[rec["pmid"]] = rec
            append_jsonl(f, rec)
            if n % 50 == 0:
                print(f"linked {n}/{len(todo)}", flush=True)

    found: dict[str, dict[str, int]] = {}
    runs = []
    for t in traces:
        pmid, question = by_id[t["id"]]["reference"]["pmid"], by_id[t["id"]]["question"]
        stored = next(e["hits"] for e in t["events"] if "hits" in e)
        labels = [{**h, "abstract": h["title"]} for h in stored if h.get("source") == "openfda"]
        qs = plans[(t["id"], t["seed"])]
        def results(name: str, k: int = PER_QUERY) -> list[list[dict]]:
            return [cache[(variant(q, name)["query"], q.get("sort"))][:k] for q in qs]
        kept = {"loop (5 per query, 8 kept)": (labels + merge(results("loop")))[:MAX_SOURCES],
                "no year ranges in the recent query": (labels + merge(results("no-year")))[:MAX_SOURCES],
                "review query without review words": (labels + merge(results("review-words")))[:MAX_SOURCES],
                "rerank top 25 per query, 8 kept": rerank(question, [q["terms"] for q in qs], labels, results("loop", POOL)),
                "citation-sorted twins first, 8 kept": (labels + merge(
                    [r for q, r in zip(qs, results("loop")) if q.get("sort")] +
                    [r for q, r in zip(qs, results("loop")) if not q.get("sort")]))[:MAX_SOURCES],
                "12 kept": (labels + merge(results("loop"), limit=12))[:12],
                "25 per query, 8 kept": (labels + merge(results("loop", POOL)))[:MAX_SOURCES],
                "25 per query, 12 kept": (labels + merge(results("loop", POOL), limit=12))[:12]}
        linked = hop(kept["loop (5 per query, 8 kept)"], links_of)
        runs.append({"id": t["id"], "seed": t["seed"], "loop_found": any(h.get("pmid") == pmid for h in kept["loop (5 per query, 8 kept)"]),
                     "hop": linked})
        kept[f"loop + top {HOP_ADD} of the citation hop"] = kept["loop (5 per query, 8 kept)"] + [{"pmid": p} for p in linked[:HOP_ADD]]
        anywhere = {f"pool: top {k} of any query": [h for r in results("loop", k) for h in r] for k in (PER_QUERY, 10, POOL, 50, FETCH)}
        anywhere["pool: top 100 of any query or the citation hop"] = anywhere[f"pool: top {FETCH} of any query"] + [{"pmid": p} for p in linked]
        for name, hits in {**anywhere, **kept}.items():
            per_q = found.setdefault(name, {})
            per_q[t["id"]] = per_q.get(t["id"], 0) + any(h.get("pmid") == pmid for h in hits)
    write_atomic(RESULTS / args.label / "hop.jsonl", "".join(json.dumps(r) + "\n" for r in runs))
    base = found["loop (5 per query, 8 kept)"]
    print(f"\n{args.label}: {len(traces)} runs on {len(base)} dev paper questions\n")
    print("| search | runs with the reference | questions | gained | lost |\n|---|---|---|---|---|")
    for name, per_q in found.items():
        gained = sorted(q for q in per_q if per_q[q] > base[q])
        lost = sorted(q for q in per_q if per_q[q] < base[q])
        print(f"| {name} | {sum(per_q.values())}/{len(traces)} | {sum(v > 0 for v in per_q.values())}/{len(per_q)} | "
              f"{len(gained)} {' '.join(gained)} | {len(lost)} {' '.join(lost)} |")
    return 0


def per_question(recs: list[dict], key: str) -> dict[str, float]:
    by: dict[str, list[float]] = {}
    for r in recs:
        by.setdefault(r["id"], []).append(float(r[key]))
    return {q: sum(v) / len(v) for q, v in by.items()}


def summary(recs: list[dict], keys: tuple[str, ...] = ("reference_found", "fact_right", "quality")) -> str:
    seeds = sorted({r["seed"] for r in recs})
    cols = []
    for key in keys:
        per_seed = [sum(r[key] for r in recs if r["seed"] == s) / max(1, sum(r["seed"] == s for r in recs)) for s in seeds]
        cols.append(f"{sum(per_seed) / len(per_seed):.3f} ({', '.join(f'{v:.3f}' for v in per_seed)})")
    ids = {r["id"] for r in recs}
    solved = sum(all(r["fact_right"] for r in recs if r["id"] == q) for q in ids)
    secs = sum(r["seconds"] for r in recs) / len(recs)
    return " | ".join(cols + [f"{solved}/{len(ids)}", f"{secs:.0f}"])


def run_counts(label: str, split: str) -> str:
    """Counted from the traces, no judge: per seed, runs, errors, runs where the split fired, and empty answers (no
    relevant note, or no [n] citation) among the runs with an answer. Questions not in the set (--questions) count under every split."""
    in_set = {it["id"]: it["split"] for it in load()}
    by_seed: dict[int, list[dict]] = {}
    for t in (json.loads(p.read_text()) for p in sorted((RESULTS / label).glob("seed*/*.json"))):
        if split == "all" or in_set.get(t["id"], split) == split:
            by_seed.setdefault(t["seed"], []).append(t)
    rows = []
    for seed, ts in sorted(by_seed.items()):
        ok = [t for t in ts if t["error"] is None]
        split_fired = sum(1 for t in ok if any(e.get("split") for e in t["events"]))
        answered = [t for t in ok if answer_of(t) is not None]
        empty = sum(1 for t in answered if not any(e["note"].get("relevant") for e in t["events"] if "note" in e)
                    or not CITE_RE.search(answer_of(t)))
        rows.append(f"| {label} | {seed} | {len(ts)} | {len(ts) - len(ok)} | {split_fired} | {empty}/{len(answered)} |")
    return "| label | seed | runs | errors | split fired | empty / answered |\n|---|---|---|---|---|---|\n" + "\n".join(rows)


def outcome_counts(label: str, split: str) -> str:
    """The traces' outcomes as the app's failure log and /failures count them (`research.counters`), so a real-use
    count and an eval row read on one scale."""
    in_set = {it["id"]: it["split"] for it in load()}
    ts = [json.loads(p.read_text()) for p in sorted((RESULTS / label).glob("seed*/*.json"))]
    ts = [t for t in ts if split == "all" or in_set.get(t["id"], split) == split]
    n = Counter(counters(t["events"])["outcome"] for t in ts)
    return (f"| {label} outcome | " + " | ".join(OUTCOMES) + " |\n|---|" + "---|" * len(OUTCOMES) + "\n"
            f"| {len(ts)} runs | " + " | ".join(str(n[o]) for o in OUTCOMES) + " |")


def judge_engines(label: str, split: str, fact_only: bool) -> str:
    """The judge engines behind a label's score rows (those the report counts), with their row counts."""
    files = ["facts.jsonl", "scores.jsonl"] if fact_only else ["scores.jsonl"]
    rows = {(r["id"], r["seed"]): r for name in files for r in read_jsonl(RESULTS / label / name)}
    n = Counter("no record" if not (j := r.get("judge")) else
                f"{'/'.join(j.get('model') or ['?'])} build {j.get('build') or '?'} speculative {j.get('speculative', '?')}"
                for r in rows.values() if split == "all" or r["split"] == split)
    return f"judge of {label}: " + "; ".join(f"{e} ({c} rows)" for e, c in sorted(n.items()))


def noise_note(net: int, mean: float | None = None) -> str:
    if (mean is not None and abs(mean) < 0.03) or abs(net) <= 2:
        return "within noise (under 0.03, or 1-2 items net)"
    return "beyond the 0.03 and 1-2 item floor; an effect also needs two control (A/A) samples"


def report(args) -> int:
    def recs(label: str) -> list[dict]:
        files = ["facts.jsonl", "scores.jsonl"] if args.fact_only else ["scores.jsonl"]
        by = {(r["id"], r["seed"]): r for name in files for r in read_jsonl(RESULTS / label / name)}
        return [r for r in by.values() if args.split == "all" or r["split"] == args.split]
    if args.base:
        diffs = record_diffs(args.label, args.base)
        if diffs:
            print(f"{args.label} and {args.base} differ in their records:\n  " + "\n  ".join(diffs),
                  file=sys.stdout if args.allow_diff else sys.stderr)
            if not args.allow_diff:
                print("not paired; pass --allow-diff to pair them anyway", file=sys.stderr)
                return 1
    for label in [args.label] + ([args.base] if args.base else []):
        print(judge_engines(label, args.split, args.fact_only) + "\n")
        print(run_counts(label, args.split) + "\n")
        print(outcome_counts(label, args.split) + "\n")
    mine = recs(args.label)
    if not mine:
        print(f"no scores for {args.label}", file=sys.stderr)
        return 1
    keys = ("reference_found", "fact_right") if args.fact_only else ("reference_found", "fact_right", "quality")
    print("| label | split | reference found | fact right |" + ("" if args.fact_only else " quality |")
          + " solved in all seeds | seconds |")
    print("|---|---|---|---|---|---|" + ("" if args.fact_only else "---|"))
    for label, rs in [(args.label, mine)] + ([(args.base, recs(args.base))] if args.base else []):
        print(f"| {label} | {args.split} | {summary(rs, keys)} |")
    if args.base:
        base = recs(args.base)
        watch = {r["id"] for r in read_jsonl(WATCH)}
        for name, skip in [("", set()), (f" without the watch list ({len(watch)} questions)", watch)]:
            if name and not skip & {r["id"] for r in mine + base}:
                continue
            m, bs = [r for r in mine if r["id"] not in skip], [r for r in base if r["id"] not in skip]
            if not paired(args, keys, m, bs, name):
                return 1
    return 0


def paired(args, keys: tuple[str, ...], mine: list[dict], base: list[dict], name: str) -> bool:
    if name:
        print(f"\n{name.strip()}:")
    for key in keys[1:]:
        a, b = per_question(mine, key), per_question(base, key)
        qs = sorted(set(a) & set(b))
        if not qs:
            print(f"no questions scored for both {args.label} and {args.base}", file=sys.stderr)
            return False
        diffs = [a[q] - b[q] for q in qs]
        ci = bootstrap(lambda idx: sum(diffs[i] for i in idx) / len(idx), len(qs))
        wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        print(f"\n{key}: {args.label} - {args.base} = {sum(diffs) / len(diffs):+.3f} over {len(qs)} questions, "
              f"95% bootstrap interval {ci[0]:+.3f} to {ci[1]:+.3f}; better on {wins}, worse on {losses} "
              f"(sign test p {sign_test(wins, losses):.3f}); {noise_note(wins - losses, sum(diffs) / len(diffs))}")
        if key == "fact_right":
            a_runs = {(r["id"], r["seed"]): r[key] for r in mine}
            b_runs = {(r["id"], r["seed"]): r[key] for r in base}
            both = sorted(set(a_runs) & set(b_runs))
            only_a = [k for k in both if a_runs[k] and not b_runs[k]]
            only_b = [k for k in both if b_runs[k] and not a_runs[k]]
            print(f"fact_right runs paired by id and seed: {len(both)}, right only in {args.label} {len(only_a)}, "
                  f"only in {args.base} {len(only_b)} (discordant {len(only_a) + len(only_b)}, sign test p "
                  f"{sign_test(len(only_a), len(only_b)):.3f}); {noise_note(len(only_a) - len(only_b))}")
    return True


def answer_of(trace: dict) -> str | None:
    return next((e["answer"]["text"] for e in trace["events"] if "answer" in e), None)


def same(args) -> int:
    """Runs of --label and --base paired by id and seed: how many plans, hits (the kept sources with the hop's picks)
    and answers are identical, and among identical answers, the fact verdicts that differ (the judge's own noise when
    the answers are the same)."""
    def runs(label: str) -> dict:
        return {(t["id"], t["seed"]): t for t in (json.loads(p.read_text()) for p in (RESULTS / label).glob("seed*/*.json"))
                if t["error"] is None}
    def verdicts(label: str) -> dict:
        return {(r["id"], r["seed"]): r["fact_right"] for name in ("facts.jsonl", "scores.jsonl")
                for r in read_jsonl(RESULTS / label / name)}
    a, b = runs(args.label), runs(args.base)
    both = sorted(set(a) & set(b))
    if not both:
        print(f"no runs of {args.label} and {args.base} share an id and seed", file=sys.stderr)
        return 1
    def event(t: dict, name: str):
        return next((e[name] for e in t["events"] if name in e), None)
    for name in ("plan", "hits"):
        differ = [k for k in both if event(a[k], name) != event(b[k], name)]
        print(f"identical {name}: {len(both) - len(differ)}/{len(both)}" + "".join(f"\n  {name} differs: {k[0]} seed {k[1]}" for k in differ))
    identical = [k for k in both if answer_of(a[k]) == answer_of(b[k])]
    print(f"{args.label} vs {args.base}: {len(both)} paired runs, identical answers {len(identical)}")
    for k in both:
        if k not in identical:
            print(f"  differs: {k[0]} seed {k[1]}")
    va, vb = verdicts(args.label), verdicts(args.base)
    judged = [k for k in identical if k in va and k in vb]
    flipped = [k for k in judged if va[k] != vb[k]]
    if judged:
        print(f"fact verdicts on identical answers: {len(judged)} judged in both, flipped {len(flipped)}"
              + "".join(f"\n  flipped: {k[0]} seed {k[1]} ({args.label} {va[k]}, {args.base} {vb[k]})" for k in flipped))
    return 0


def gate_fact(args) -> int:
    """Answers the gate sent back for a rewrite: the fact verdict on the first checked text against the final answer's
    (from facts.jsonl or scores.jsonl), so a rewrite that drops the reference fact shows. Needs traces whose gate events
    carry their text; verdicts on the first texts go to gate_facts.jsonl."""
    chat = Chat(args.judge_url, read_key(args.judge_key_file), args.judge_model, timeout=1800)
    by_id = {it["id"]: it for it in load()}
    final = {(r["id"], r["seed"]): r["fact_right"] for name in ("facts.jsonl", "scores.jsonl")
             for r in read_jsonl(RESULTS / args.label / name)}
    path = RESULTS / args.label / "gate_facts.jsonl"
    done = {(r["id"], r["seed"]): r for r in read_jsonl(path)}
    todo, untexted = [], 0
    for p in sorted((RESULTS / args.label).glob("seed*/*.json")):
        t = json.loads(p.read_text())
        gates = [e["gate"] for e in t["events"] if "gate" in e]
        if t["error"] is None and len(gates) > 1:
            if "text" not in gates[0]:
                untexted += 1
            elif (t["id"], t["seed"]) not in done:
                todo.append((t, gates[0]["text"]))
    print(f"{len(todo)} first gate texts to judge for {args.label} ({untexted} rewritten answers carry no gate text)")
    def one(job):
        t, text = job
        it = by_id[t["id"]]
        v = judge(chat, FACT_PROMPT, fact_message(it, text))
        return {"id": t["id"], "seed": t["seed"], "fact_right": v["verdict"] == "yes", "fact_why": v.get("why", "")}
    with path.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        for rec in pool.map(one, todo):
            append_jsonl(f, rec)
            done[(rec["id"], rec["seed"])] = rec
    pairs = [(r["fact_right"], final[k]) for k, r in done.items() if k in final]
    lost = sorted(f"{k[0]} seed {k[1]}" for k, r in done.items() if k in final and r["fact_right"] and not final[k])
    print(f"rewritten answers judged before and after: {len(pairs)}; fact right before and after "
          f"{sum(a and b for a, b in pairs)}, lost by the rewrite {len(lost)}, gained {sum(b and not a for a, b in pairs)}"
          + "".join(f"\n  lost: {x}" for x in lost))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "score", "report", "replay", "review", "failures", "gate", "retrieval",
                                        "support-check", "hop-pick", "same", "gate-fact"])
    ap.add_argument("--label", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8087/v1")
    ap.add_argument("--key-file")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--split", choices=["heldout", "dev", "all"], default="heldout")
    ap.add_argument("--judge-url")
    ap.add_argument("--judge-key-file")
    ap.add_argument("--judge-model")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ids", help="run, replay: only these question ids (comma-separated)")
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="run, replay: sample with the seed plus this (a second sample of the same runs); the trace "
                         "keeps the stored seed for pairing and records sampling_seed")
    ap.add_argument("--reverse", action="store_true",
                    help="run: the runs to do in reverse order, so a second process on the same label meets the first in "
                         "the middle (each skips runs the other has finished)")
    ap.add_argument("--base", help="report: the label to compare with, paired per question")
    ap.add_argument("--allow-diff", action="store_true",
                    help="report: pair the two labels even when their records (servers, rules, judge) differ")
    ap.add_argument("--gate", action="store_true", help="run, replay: the loop with its gate (salve.research.check)")
    ap.add_argument("--no-research", action="store_true",
                    help="run: the control row, the doctor's plain chat answer (Pipeline.consult, ladder off) without "
                         "search or sources; only fact right is meaningful")
    ap.add_argument("--rules", type=Path, default=RULES, help="run, replay: the rules folder (default salve/rules)")
    ap.add_argument("--keep", type=int, default=MAX_SOURCES, help=f"run: merged hits kept for the reader (default {MAX_SOURCES})")
    ap.add_argument("--labels", help="review: the truth is this hand-label file (<label>/<LABELS>.jsonl, label "
                                     "supported/unsupported per sentence) instead of the judge; only labelled answers")
    ap.add_argument("--fact-prompt", choices=list(FACT_PROMPTS), default="base",
                    help="score: the fact judge's prompt; numeric adds the tolerance rule for numbers")
    ap.add_argument("--fact-only", action="store_true",
                    help="score: only the fact verdict, one judge call per answer, into facts.jsonl (a later full "
                         "score reuses it); report: fact right from facts.jsonl and scores.jsonl")
    ap.add_argument("--plan-prompt", type=Path, help="run: a file whose text replaces the planner's prompt (a candidate)")
    ap.add_argument("--hop", action="store_true",
                    help="run: the citation hop after the merge (papers the kept ones cite or are cited by, picked by the model)")
    ap.add_argument("--rounds", type=int, default=1, choices=[1, 2],
                    help="run: 2 gives a question that does not split a second planning round before the merge")
    ap.add_argument("--subs", action="store_true",
                    help="run: a broad question is split into sub-questions, each searched and read on its own")
    ap.add_argument("--questions", type=Path,
                    help="run: a jsonl of {id, question} instead of the set (no reference: traces only, not scored)")
    ap.add_argument("--tape", help="run: a recording of the search's answers in eval/results/research/tapes/<name>/ "
                                   "(Europe PMC, Crossref, openFDA, one file per request)")
    ap.add_argument("--tape-mode", choices=["record", "replay"], default="replay",
                    help="run: record keeps live answers the tape lacks (and serves those it has); replay serves only "
                         "the tape, a request it lacks fails the run (TapeMiss)")
    ap.add_argument("--search-only", action="store_true",
                    help="run: stop each run after the search (plan, search, kept sources; no reader or writer): "
                         "reference found without an answer")
    ap.add_argument("--reasons", action="store_true",
                    help="score: judge again, keeping the reasons, the cited sentences of scored answers with an "
                         "unsupported one, into reasons.jsonl (for labels scored before reasons were kept)")
    ap.add_argument("--draft", action="store_true",
                    help="run: the draft-first writer, the doctor's plain answer revised with the notes")
    ap.add_argument("--draft-from", help="replay: a --no-research label whose answers are the drafts (same id and seed)")
    ap.add_argument("--role", choices=["reader", "writer"], help="replay: the role to run again")
    ap.add_argument("--reviewer-url", help="run, replay, review: the reviewer model's server (another model than --url)")
    ap.add_argument("--reviewer-model", help="its model name (also the name in review-<name>.jsonl)")
    ap.add_argument("--reviewer-key-file")
    ap.add_argument("--reader-url", help="run, replay: another model's server that writes the notes (the reader role)")
    ap.add_argument("--reader-model", help="its model name")
    ap.add_argument("--reader-key-file")
    ap.add_argument("--writer-url", help="run, replay: another model's server that writes the answer (the writer role)")
    ap.add_argument("--writer-model", help="its model name")
    ap.add_argument("--writer-key-file")
    ap.add_argument("--source", help="replay: the label whose stored traces are replayed")
    ap.add_argument("--variants", default="base,quote,think",
                    help=f"support-check: support judges to check, of {', '.join(SUPPORT_JUDGES)}")
    args = ap.parse_args()
    if args.command in ("score", "support-check", "gate-fact") and not args.judge_url:
        ap.error(f"{args.command} needs --judge-url")
    if args.command == "review" and not args.reviewer_url:
        ap.error("review needs --reviewer-url")
    if args.command == "replay" and not (args.role and args.source):
        ap.error("replay needs --role and --source")
    return {"run": run, "score": score, "report": report, "replay": replay, "review": replay_review, "failures": failures,
            "gate": replay_gate, "retrieval": retrieval, "support-check": support_check,
            "hop-pick": hop_pick, "same": same, "gate-fact": gate_fact}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
