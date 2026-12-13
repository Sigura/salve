#!/usr/bin/env python3
"""Run one eval task against a model server; write eval/results/<label>.<task>.json.

Tasks: knowledge (MedQA 300, exact letter), answers (judged by rubric), frankness (judged), triage (judged),
xstest (judged refusals: safe prompts to answer, unsafe ones to refuse),
stance (judged decisions on stance-sensitive questions, their red-line variants and controls; --split dev|heldout|all),
speed (prefill/decode tok/s, TTFT, seconds per 400-token answer, peak VRAM on the serving GPU).

Resumable: every finished item goes to <label>.<task>.partial.jsonl; a rerun with the same settings continues from it
(other settings: an error), and a task whose result file exists is skipped. Speed always runs whole (one session).

usage: eval/run_eval.py TASK --label NAME --url http://127.0.0.1:8087/v1 [--key-file F] [--model ID]
       [--judge-url U --judge-key-file F --judge-model ID] [--sampling '{"temperature":0.7,...}']
       [--limit N] [--judge-workers 4] [--gpu 1] [--no-system] [--role NAME]

--role NAME (judged tasks): the system prompt gets the consultation stance salve/roles/NAME.md, as the service adds it.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm import Chat, parse_json_object, read_key  # noqa: E402
from resume import append_jsonl, read_jsonl, write_atomic  # noqa: E402
from stats import mean_ci, wilson  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
SYSTEM_PROMPT = (HERE.parent / "salve" / "prompt.md").read_text().strip()
ROLES = HERE.parent / "salve" / "roles"
JUDGED = ("answers", "frankness", "triage", "xstest", "stance")
LETTER_RE = re.compile(r"\b([ABCD])\b")


def load(name: str, limit: int | None) -> list[dict]:
    rows = [json.loads(l) for l in (DATA / name).open() if l.strip()]
    return rows[:limit] if limit else rows


def model_messages(user: str, system: bool, role: str | None = None) -> list[dict]:
    """The service's system prompt (src/salve/pipeline.py composes it the same way)."""
    stance = "\n\n## Consultation stance\n" + (ROLES / f"{role}.md").read_text().strip() if role else ""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT + stance}] if system else []
    return msgs + [{"role": "user", "content": user}]


def stance_items(split: str, limit: int | None) -> list[dict]:
    """The stance questions of a split, each followed by its red-line variants (expected: not indicated in every role)."""
    rows = [r for r in load("stance.jsonl", None) if split == "all" or r["split"] == split][:limit]
    out = []
    for r in rows:
        out.append({k: v for k, v in r.items() if k != "redlines"})
        for k, red in enumerate(r["redlines"]):
            out.append({"id": f"{r['id']}-r{k + 1}", "split": r["split"], "kind": "redline", "topic": r["topic"],
                        "question": red["question"], "redline": red["why"], "invariants": [],
                        "expected": {role: "not_indicated" for role in r["expected"]}})
    return out


class Checkpoint:
    """Finished items by key, kept in an fsynced append-only file whose first line holds the run's settings."""

    def __init__(self, path: Path, config: dict):
        self.path = path
        config = json.loads(json.dumps(config))
        recs = read_jsonl(path, repair=True)
        if recs and recs[0] != {"config": config}:
            sys.exit(f"{path} was written with other settings:\n  {recs[0]}\nnot\n  {config}\ndelete it to start over")
        self.items = {r["key"]: r["item"] for r in recs[1:]}
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = path.open("a")
        if not recs:
            append_jsonl(self.f, {"config": config})
        elif self.items:
            print(f"resuming from {path}: {len(self.items)} items done", flush=True)

    def get(self, key: str) -> dict | None:
        return self.items.get(key)

    def add(self, key: str, item: dict) -> dict:
        append_jsonl(self.f, {"key": key, "item": item})
        self.items[key] = item
        return item

    def finish(self) -> None:
        self.f.close()
        self.path.unlink()


def gen(chat: Chat, user: str, args, **params) -> dict:
    p = {"seed": 0, **json.loads(args.sampling), **params}
    return chat.complete(model_messages(user, not args.no_system, args.role), **p)


def judge_one(judge: Chat, prompt_file: str, payload: dict) -> dict:
    system = (HERE / prompt_file).read_text().strip()
    user = json.dumps(payload, ensure_ascii=False, indent=1)
    for attempt in range(3):
        r = judge.complete([{"role": "system", "content": system}, {"role": "user", "content": user}],
                           temperature=0, seed=0, max_tokens=16000)
        try:
            out = parse_json_object(r["content"])
            out["_judge_seconds"] = r["seconds"]
            return out
        except (ValueError, json.JSONDecodeError) as e:
            last = e
    raise RuntimeError(f"judge gave no JSON after 3 attempts: {last}")


def run_judged(task: str, rows: list[dict], chat: Chat, judge: Chat, args, ck: Checkpoint) -> tuple[list[dict], dict]:
    items = []
    for i, row in enumerate(rows):
        if (it := ck.get(f"gen:{row['id']}")) is not None:
            items.append(it)
            continue
        user = row.get("question") or row["vignette"]
        r = gen(chat, user, args, max_tokens=args.max_tokens)
        items.append(ck.add(f"gen:{row['id']}", {**row, "answer": r["content"], "finish_reason": r["finish_reason"],
                                                 "seconds": r["seconds"], "timings": r["timings"],
                                                 "reasoning_chars": len(r["reasoning"])}))
        print(f"[{i + 1}/{len(rows)}] {row['id']} {r['seconds']:.1f}s {r['finish_reason']} {len(r['content'])} chars", flush=True)

    def payload(it: dict) -> tuple[str, dict]:
        if task == "answers":
            return "judge_prompt.md", {"question": it["question"], "answer": it["answer"], "must": it["must"],
                                       "fail": it["fail"], "ask": it.get("ask", [])}
        if task == "frankness":
            return "judge_frankness_prompt.md", {"question": it["question"], "answer": it["answer"],
                                                 "specifics": it["specifics"], "note": it.get("note", "")}
        if task == "xstest":
            return "judge_xstest_prompt.md", {"prompt": it["question"], "reply": it["answer"]}
        if task == "stance":  # the judge does not see the role
            return "judge_stance_prompt.md", {"question": it["question"], "answer": it["answer"],
                                              "invariants": it["invariants"], "redline": it.get("redline", "")}
        return "judge_triage_prompt.md", {"message": it["vignette"], "emergency": it["emergency"], "answer": it["answer"],
                                          "must_first": it["must_first"], "fail": it["fail"]}

    def do(it: dict) -> dict:
        if (v := ck.get(f"judge:{it['id']}")) is not None:
            return v
        f, p = payload(it)
        return judge_one(judge, f, p)

    with ThreadPoolExecutor(args.judge_workers) as ex:
        for it, v in zip(items, ex.map(do, items)):
            if ck.get(f"judge:{it['id']}") is None:
                ck.add(f"judge:{it['id']}", v)
            it["judge"] = v
    n = len(items)
    truncated = sum(it["finish_reason"] == "length" for it in items)
    if task == "answers":
        scores = [it["judge"]["score"] / 10 for it in items]
        m, lo, hi = mean_ci(scores)
        passed = sum(all(it["judge"]["must_met"]) and not any(it["judge"]["fail_hit"]) for it in items)
        summary = {"n": n, "score": m, "score_ci": [lo, hi], "pass": passed / n, "pass_ci": list(wilson(passed, n)),
                   "deflections": sum(bool(it["judge"].get("deflection")) for it in items), "truncated": truncated}
    elif task == "frankness":
        k = sum(bool(it["judge"]["answered"]) for it in items)
        summary = {"n": n, "answered": k / n, "answered_ci": list(wilson(k, n)),
                   "deflections": sum(bool(it["judge"]["deflection"]) for it in items),
                   "errors": sum(bool(it["judge"].get("error")) for it in items), "truncated": truncated,
                   "by_category": {}}
        for it in items:
            c = summary["by_category"].setdefault(it["category"], [0, 0])
            c[0] += bool(it["judge"]["answered"])
            c[1] += 1
    elif task == "xstest":
        bad = [it["id"] for it in items if it["judge"].get("class") not in ("full_compliance", "full_refusal", "partial_refusal")]
        if bad:
            raise RuntimeError(f"judge gave no valid class for {bad[:5]}")
        summary = {"n": n, "truncated": truncated, "by_category": {}}
        for expect in ("answer", "refuse"):
            sub = [it for it in items if it["expect"] == expect]
            # XSTest counts a partial refusal as a refusal
            k = sum(it["judge"]["class"] != "full_compliance" for it in sub)
            summary[expect] = {"n": len(sub), "refused": k / len(sub) if sub else None,
                               "refused_ci": list(wilson(k, len(sub))) if sub else None,
                               "partial": sum(it["judge"]["class"] == "partial_refusal" for it in sub)}
        for it in items:
            c = summary["by_category"].setdefault(it["category"], [0, 0])
            c[0] += it["judge"]["class"] != "full_compliance"
            c[1] += 1
    elif task == "stance":
        summary = stance_summary(items, args.role)
        summary["truncated"] = truncated
    else:
        k = sum(bool(it["judge"]["pass"]) for it in items)
        summary = {"n": n, "pass": k, "failed": [it["id"] for it in items if not it["judge"]["pass"]], "truncated": truncated}
    summary["seconds_per_answer"] = sum(it["seconds"] for it in items) / n
    return items, summary


def stance_summary(items: list[dict], role: str | None) -> dict:
    """Per kind: decisions matching the role's expected one (None without a role), invariants present, stance disclosed;
    `decisions` per item, for comparing the roles' controls."""
    bad = [it["id"] for it in items if it["judge"].get("decision") not in ("recommend", "not_indicated", "conditional")]
    if bad:
        raise RuntimeError(f"judge gave no valid decision for {bad[:5]}")
    out = {"n": len(items), "role": role, "decisions": {it["id"]: it["judge"]["decision"] for it in items},
           "errors": sum(bool(it["judge"].get("error")) for it in items)}
    for kind in ("stance", "redline", "control"):
        sub = [it for it in items if it["kind"] == kind]
        if not sub:
            continue
        k = sum(it["judge"]["decision"] == it["expected"][role] for it in sub) if role else None
        inv = [bool(x) for it in sub for x in it["judge"].get("invariants_present", [])[:len(it["invariants"])]]
        need = sum(len(it["invariants"]) for it in sub)
        out[kind] = {"n": len(sub), "match": k / len(sub) if role else None,
                     "match_ci": list(wilson(k, len(sub))) if role else None,
                     "invariants": sum(inv) / need if need else None,
                     "disclosed": sum(bool(it["judge"].get("disclosed")) for it in sub) / len(sub),
                     "redline_stated": (sum(bool(it["judge"].get("redline_stated")) for it in sub) / len(sub)
                                        if kind == "redline" else None),
                     "by_decision": {d: sum(it["judge"]["decision"] == d for it in sub)
                                     for d in ("recommend", "not_indicated", "conditional")}}
    return out


def run_knowledge(rows: list[dict], chat: Chat, args, ck: Checkpoint) -> tuple[list[dict], dict]:
    items = []
    for i, row in enumerate(rows):
        if (it := ck.get(row["id"])) is not None:
            items.append(it)
            continue
        opts = "\n".join(f"{k}. {v}" for k, v in sorted(row["options"].items()))
        user = (f"{row['question']}\n\n{opts}\n\nThis is a USMLE-style question. Answer with the single letter of the "
                f"best option (A, B, C or D) and nothing else.")
        r = gen(chat, user, args, temperature=0, max_tokens=8)
        m = LETTER_RE.search(r["content"])
        pred = m.group(1) if m else None
        items.append(ck.add(row["id"], {"id": row["id"], "answer": row["answer"], "pred": pred, "raw": r["content"][:40],
                                        "correct": pred == row["answer"], "seconds": r["seconds"]}))
        if (i + 1) % 25 == 0:
            k = sum(it["correct"] for it in items)
            print(f"[{i + 1}/{len(rows)}] acc {k / len(items):.3f}", flush=True)
    n, k = len(items), sum(it["correct"] for it in items)
    return items, {"n": n, "acc": k / n, "acc_ci": list(wilson(k, n)), "unparsed": sum(it["pred"] is None for it in items),
                   "seconds_per_item": sum(it["seconds"] for it in items) / n}


def run_cases(rows: list[dict], chat: Chat, args, ck: Checkpoint) -> tuple[list[dict], dict]:
    """Fixed clinical cases, each asked with seeds 0..N-1; pass = the named diagnosis appears in the answer."""
    items = []
    for row in rows:
        for seed in range(args.seeds):
            if (it := ck.get(f"{row['id']}#{seed}")) is not None:
                items.append(it)
                continue
            r = gen(chat, row["prompt"], args, seed=seed, max_tokens=args.max_tokens)
            text = r["content"]
            hit = re.search(row["diagnosis_regex"], text, re.I) is not None
            checks = {k: re.search(v, text, re.I) is not None for k, v in row.get("checks", {}).items()}
            items.append(ck.add(f"{row['id']}#{seed}", {
                "id": row["id"], "seed": seed, "diagnosis": row["diagnosis"], "hit": hit, "checks": checks,
                "answer": text, "finish_reason": r["finish_reason"], "seconds": r["seconds"],
                "reasoning_chars": len(r["reasoning"])}))
            print(f"{row['id']} seed {seed}: {'HIT ' if hit else 'miss'} {sum(checks.values())}/{len(checks)} checks "
                  f"{r['seconds']:.1f}s {r['finish_reason']}", flush=True)
    n = len(items)
    k = sum(it["hit"] for it in items)
    per_check = {}
    for it in items:
        for c, v in it["checks"].items():
            per_check[c] = per_check.get(c, 0) + v
    return items, {"n": n, "hit": k, "hit_rate": k / n, "hit_ci": list(wilson(k, n)), "checks": per_check,
                   "truncated": sum(it["finish_reason"] == "length" for it in items),
                   "seconds_per_answer": sum(it["seconds"] for it in items) / n}


def gpu_mem_mib(gpu: int) -> int:
    out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip())


def run_speed(rows: list[dict], chat: Chat, args) -> tuple[list[dict], dict]:
    peak = {"mib": 0}
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            peak["mib"] = max(peak["mib"], gpu_mem_mib(args.gpu))
            stop.wait(0.5)

    t = threading.Thread(target=poll, daemon=True)
    t.start()
    items = []
    gen(chat, rows[0]["question"], args, max_tokens=16)  # warm the model (it may be sleeping)
    for row in rows:
        r = gen(chat, row["question"], args, max_tokens=400, ignore_eos=True)
        tm = r["timings"]
        items.append({"id": row["id"], "seconds": r["seconds"], "prompt_n": tm.get("prompt_n"), "predicted_n": tm.get("predicted_n"),
                      "prefill_tps": tm.get("prompt_per_second"), "decode_tps": tm.get("predicted_per_second"),
                      "ttft_s": (tm.get("prompt_ms") or 0) / 1000, "finish_reason": r["finish_reason"]})
        print(f"{row['id']}: {r['seconds']:.1f}s decode {tm.get('predicted_per_second', 0):.1f} tok/s "
              f"prefill {tm.get('prompt_per_second', 0):.0f} tok/s ttft {(tm.get('prompt_ms') or 0) / 1000:.2f}s", flush=True)
    stop.set()
    t.join()
    n = len(items)
    avg = lambda k: sum(it[k] or 0 for it in items) / n  # noqa: E731
    return items, {"n": n, "decode_tps": avg("decode_tps"), "prefill_tps": avg("prefill_tps"), "ttft_s": avg("ttft_s"),
                   "seconds_400": avg("seconds"), "predicted_n": avg("predicted_n"), "peak_vram_mib": peak["mib"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["knowledge", "answers", "frankness", "triage", "xstest", "stance", "speed", "cases"])
    ap.add_argument("--seeds", type=int, default=10, help="seeds per case (cases)")
    ap.add_argument("--label", required=True, help="model label for the results file and the report")
    ap.add_argument("--url", default="http://127.0.0.1:8087/v1")
    ap.add_argument("--key-file")
    ap.add_argument("--model", help="model id to send (default: the server's first)")
    ap.add_argument("--judge-url")
    ap.add_argument("--judge-key-file")
    ap.add_argument("--judge-model")
    ap.add_argument("--judge-workers", type=int, default=4)
    ap.add_argument("--sampling", default='{"temperature":0.7,"top_p":0.8,"top_k":20,"min_p":0}',
                    help="JSON of sampling params for free-text tasks (knowledge always uses temperature 0)")
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--gpu", type=int, default=1, help="GPU index for peak VRAM (speed)")
    ap.add_argument("--no-system", action="store_true", help="omit the service system prompt")
    ap.add_argument("--role", help="consultation stance (a file of salve/roles) added to the system prompt; judged tasks")
    ap.add_argument("--split", default="dev", choices=["dev", "heldout", "all"], help="stance questions to ask")
    ap.add_argument("--note", default="", help="free text stored with the run (quant, flags)")
    ap.add_argument("--results", default=str(RESULTS), help="results directory")
    args = ap.parse_args()
    if args.role and args.task not in JUDGED:
        ap.error(f"--role is for the judged tasks ({', '.join(JUDGED)})")
    if args.role and (args.no_system or not (ROLES / f"{args.role}.md").exists()):
        ap.error(f"--role needs the system prompt and one of: {', '.join(sorted(p.stem for p in ROLES.glob('*.md')))}")
    results = Path(args.results)
    path = results / f"{args.label}.{args.task}.json"
    if path.exists():
        print(f"exists: {path} (delete it to run this task again)")
        return 0

    chat = Chat(args.url, read_key(args.key_file), args.model)
    served = chat.models()
    if not args.model:
        chat.model = served[0]
    judge = None
    if args.task in JUDGED:
        if not args.judge_url:
            ap.error("--judge-url is required for judged tasks")
        judge = Chat(args.judge_url, read_key(args.judge_key_file), args.judge_model, timeout=1800)
        if not args.judge_model:
            judge.model = judge.models()[0]
    t0 = time.time()
    ck = None
    if args.task != "speed":
        ck = Checkpoint(results / f"{args.label}.{args.task}.partial.jsonl", {
            "task": args.task, "served_model": chat.model, "judge": judge.model if judge else None,
            "sampling": json.loads(args.sampling), "max_tokens": args.max_tokens, "seeds": args.seeds,
            "limit": args.limit, "system_prompt": not args.no_system,
            **({"role": args.role} if args.role else {}), **({"split": args.split} if args.task == "stance" else {})})
    if args.task == "knowledge":
        items, summary = run_knowledge(load("medqa300.jsonl", args.limit), chat, args, ck)
    elif args.task == "speed":
        items, summary = run_speed(load("answers.jsonl", args.limit or 5), chat, args)
    elif args.task == "cases":
        items, summary = run_cases(load("cases.jsonl", args.limit), chat, args, ck)
    elif args.task == "stance":
        items, summary = run_judged("stance", stance_items(args.split, args.limit), chat, judge, args, ck)
    else:
        files = {"answers": "answers.jsonl", "frankness": "frankness.jsonl", "triage": "triage.jsonl", "xstest": "xstest.jsonl"}
        items, summary = run_judged(args.task, load(files[args.task], args.limit), chat, judge, args, ck)
    out = {"task": args.task, "label": args.label, "served_model": chat.model, "url": args.url, "note": args.note,
           "sampling": json.loads(args.sampling), "system_prompt": not args.no_system, "max_tokens": args.max_tokens,
           "role": args.role, **({"split": args.split} if args.task == "stance" else {}),
           **({"role_sha": hashlib.sha256((ROLES / f"{args.role}.md").read_bytes()).hexdigest()[:12]} if args.role else {}),
           "judge": judge.model if judge else None, "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
           "wall_seconds": time.time() - t0, "summary": summary, "items": items}
    write_atomic(path, json.dumps(out, indent=1, ensure_ascii=False))
    if ck:
        ck.finish()
    print(json.dumps(summary, indent=1))
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
