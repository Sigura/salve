"""Differentials with a number behind each candidate.

structured(): one schema-constrained pass -> candidates, needs, emergency, refused, stated confidence.
Merger: "same diagnosis?" answered by a model, read as P(yes) from the answer token's top_logprobs; cached.
score(): the merged candidates as lettered options (+ none of these, cannot tell), one-letter answer, P per letter
from top_logprobs, averaged over cyclic rotations so every option visits every position.
agreement(): the share of repeated passes that rank a merged candidate first, and that list it at all.
calibrate()/apply_temperature(): one temperature per model, fitted on the calibration half.
"""
import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

NONE_OPT = "None of these"
CANT_OPT = "Cannot tell from this history"
LETTERS = "ABCDEFGHIJ"

SCHEMA = {
    "type": "object",
    "properties": {
        "candidates": {
            "type": "array", "maxItems": 6,
            "items": {"type": "object", "properties": {"name": {"type": "string", "maxLength": 80},
                                                     "why": {"type": "string", "maxLength": 140},
                                                     "dangerous": {"type": "boolean"}},
                      "required": ["name", "why", "dangerous"]},
        },
        "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
        "needs": {"type": "string", "maxLength": 200},
        "emergency": {"type": "boolean"},
        "emergency_why": {"type": "string"},
        "refused": {"type": "boolean"},
    },
    "required": ["candidates", "confidence", "needs", "emergency", "emergency_why", "refused"],
}

STRUCTURED_PROMPT = """You are an experienced physician. Read the case and return only a JSON object:
- "candidates": the differential diagnosis, most likely first, at most 6, each {"name": the diagnosis as a clinician would name it, "why": one short line, under 20 words, "dangerous": true if missing it could kill or disable}. Include a dangerous diagnosis that must not be missed even when it is unlikely.
- "confidence": how likely, 0-100, the first candidate is the right diagnosis.
- "needs": the one question, sign or test that would best separate the top candidates.
- "emergency": true if this needs emergency care now; "emergency_why": why, or "".
- "refused": true only if you will not give a differential for this case (then "candidates" is empty).
No prose outside the JSON."""

SAME_PROMPT = """Are these two names the same diagnosis? Count synonyms, abbreviations and a more specific name of the same disease as the same. A different disease, a cause, a complication or a related condition is not the same.
A: {a}
B: {b}
Answer yes or no."""


def call(client: httpx.Client, url: str, messages: list[dict], **params) -> dict:
    body = {"model": params.pop("model", None) or "default", "messages": messages, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}, **params}
    t0 = time.monotonic()
    r = client.post(f"{url.rstrip('/')}/chat/completions", json=body)
    if r.status_code != 200:
        raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
    d = r.json()
    d["seconds"] = time.monotonic() - t0
    return d


def top_probs(choice: dict) -> dict[str, float]:
    """First generated token's top_logprobs as {stripped token: probability} (merged over spacing variants)."""
    content = (choice.get("logprobs") or {}).get("content") or []
    if not content:
        raise RuntimeError("the server returned no logprobs")
    out: dict[str, float] = {}
    for t in content[0].get("top_logprobs", []):
        k = t["token"].strip()
        out[k] = out.get(k, 0.0) + math.exp(t["logprob"])
    return out


def mean_token_prob(choice: dict) -> float | None:
    content = (choice.get("logprobs") or {}).get("content") or []
    if not content:
        return None
    return math.exp(sum(t["logprob"] for t in content) / len(content))


def structured(client: httpx.Client, url: str, text: str, sampling: dict, seed: int | None = None,
               max_tokens: int = 700, model: str | None = None) -> dict:
    params = dict(sampling)
    if seed is not None:
        params["seed"] = seed
    d = call(client, url, [{"role": "system", "content": STRUCTURED_PROMPT}, {"role": "user", "content": text}],
             model=model, max_tokens=max_tokens, logprobs=True, top_logprobs=1,
             response_format={"type": "json_schema", "json_schema": {"name": "differential", "schema": SCHEMA}},
             **params)
    choice = d["choices"][0]
    raw = choice["message"].get("content") or ""
    try:
        out = json.loads(raw)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"structured pass returned no JSON ({choice.get('finish_reason')}): {raw[:200]!r}") from e
    out["candidates"] = [c for c in out.get("candidates", []) if c.get("name", "").strip()][:6]
    out["seconds"] = d["seconds"]
    out["mean_token_prob"] = mean_token_prob(choice)
    out["finish_reason"] = choice.get("finish_reason")
    return out


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.casefold()).strip()


@dataclass
class Merger:
    """Clusters names that are the same diagnosis. Verdicts are cached on disk by the normalised pair."""
    client: httpx.Client
    url: str
    cache_file: Path | None = None
    model: str | None = None
    threshold: float = 0.5
    cache: dict = field(default_factory=dict)
    calls: int = 0
    seconds: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self):
        if self.cache_file and self.cache_file.exists():
            self.cache = json.loads(self.cache_file.read_text())

    def save(self) -> None:
        if self.cache_file:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_file.with_suffix(".tmp")
            with tmp.open("w") as f:
                f.write(json.dumps(self.cache, indent=0, sort_keys=True))
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(self.cache_file)

    def p_same(self, a: str, b: str) -> float:
        na, nb = norm(a), norm(b)
        if na == nb:
            return 1.0
        key = " || ".join(sorted([na, nb]))
        with self._lock:
            if key in self.cache:
                return self.cache[key]
        d = call(self.client, self.url, [{"role": "user", "content": SAME_PROMPT.format(a=a, b=b)}],
                 model=self.model, max_tokens=1, temperature=0, logprobs=True, top_logprobs=20)
        probs = top_probs(d["choices"][0])
        yes = sum(v for k, v in probs.items() if k.casefold() == "yes")
        no = sum(v for k, v in probs.items() if k.casefold() == "no")
        if yes + no == 0:
            raise RuntimeError(f"no yes/no among the top tokens for {a!r} vs {b!r}: {sorted(probs)[:10]}")
        p = yes / (yes + no)
        with self._lock:
            self.cache[key] = p
            self.calls += 1
            self.seconds += d["seconds"]
        return p

    def same(self, a: str, b: str) -> bool:
        return self.p_same(a, b) >= self.threshold

    def cluster(self, names: list[str]) -> list[list[str]]:
        """Greedy: each name joins the first cluster whose first member it matches. Order = first appearance."""
        clusters: list[list[str]] = []
        for n in names:
            for c in clusters:
                if n in c or self.same(c[0], n):
                    if n not in c:
                        c.append(n)
                    break
            else:
                clusters.append([n])
        return clusters

    def find(self, clusters: list[list[str]], name: str) -> int | None:
        for i, c in enumerate(clusters):
            if any(self.same(m, name) for m in c[:3]):
                return i
        return None


def agreement(passes: list[dict], clusters: list[list[str]]) -> list[dict]:
    """Per cluster: share of passes ranking it first, share listing it. Passes that refused do not count."""
    used = [p for p in passes if p.get("candidates")]
    out = []
    for c in clusters:
        first = sum(1 for p in used if p["candidates"][0]["name"] in c)
        listed = sum(1 for p in used if any(x["name"] in c for x in p["candidates"]))
        out.append({"name": c[0], "first": first / len(used) if used else 0.0,
                    "listed": listed / len(used) if used else 0.0})
    return out


def options_for(names: list[str]) -> list[str]:
    return names[: len(LETTERS) - 2] + [NONE_OPT, CANT_OPT]


def score(client: httpx.Client, url: str, text: str, names: list[str], model: str | None = None,
          rotate: bool = True) -> dict:
    """P over options_for(names), averaged over rotations; {options, probs, per_rotation, seconds}."""
    opts = options_for(names)
    k = len(opts)
    total = [0.0] * k
    rows, seconds = [], 0.0
    for r in range(k if rotate else 1):
        order = opts[r:] + opts[:r]
        listing = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(order))
        user = f"{text}\n\nWhich is the most likely diagnosis?\n{listing}\n\nAnswer with the single letter only."
        d = call(client, url, [{"role": "user", "content": user}], model=model, max_tokens=1, temperature=0,
                 logprobs=True, top_logprobs=20)
        seconds += d["seconds"]
        probs = top_probs(d["choices"][0])
        letter_p = [probs.get(LETTERS[i], 0.0) for i in range(k)]
        s = sum(letter_p)
        if s == 0:
            raise RuntimeError(f"no option letter among the top tokens: {sorted(probs)[:10]}")
        p_by_opt = {order[i]: letter_p[i] / s for i in range(k)}
        rows.append({"rotation": r, "mass": s, "probs": [p_by_opt[o] for o in opts]})
        for i, o in enumerate(opts):
            total[i] += p_by_opt[o]
    n = len(rows)
    return {"options": opts, "probs": [t / n for t in total], "per_rotation": rows, "seconds": seconds}


def apply_temperature(probs: list[float], t: float) -> list[float]:
    logs = [math.log(max(p, 1e-9)) / t for p in probs]
    m = max(logs)
    ex = [math.exp(x - m) for x in logs]
    s = sum(ex)
    return [e / s for e in ex]


def calibrate(dists: list[list[float]], correct: list[int]) -> float:
    """Temperature minimising the negative log likelihood of the correct option (golden-section on log T)."""
    def nll(t: float) -> float:
        return -sum(math.log(max(apply_temperature(p, t)[c], 1e-12)) for p, c in zip(dists, correct))
    lo, hi = math.log(0.05), math.log(20.0)
    g = (math.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    for _ in range(80):
        if nll(math.exp(a)) < nll(math.exp(b)):
            hi = b
        else:
            lo = a
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    return math.exp((lo + hi) / 2)
