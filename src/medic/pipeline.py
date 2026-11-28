"""The consultation pipeline: system prompt, per-conversation history with a TTL, trimming, thinking stripped.

Shared by the HTTP service (and so by the chat page and the Telegram bot) and by the eval.
Nothing here writes conversation text anywhere; logs carry sizes and timings only.
"""
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import httpx

log = logging.getLogger("medic")
PROMPT_FILE = Path(__file__).resolve().parents[2] / "medic" / "prompt.md"
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)
CHARS_PER_TOKEN = 3.5  # conservative for English medical text; the budget is in characters


@dataclass
class Settings:
    model_url: str = os.environ.get("MEDIC_MODEL_URL", "http://127.0.0.1:8087/v1")
    key_file: str | None = os.environ.get("MEDIC_MODEL_KEY_FILE")
    ctx_tokens: int = int(os.environ.get("MEDIC_CTX", "16384"))
    max_tokens: int = int(os.environ.get("MEDIC_MAX_TOKENS", "1500"))
    ttl_sec: int = int(os.environ.get("MEDIC_TTL_SEC", str(12 * 3600)))
    sampling: dict = field(default_factory=lambda: json.loads(os.environ.get("MEDIC_SAMPLING", '{"temperature":0.7,"top_p":0.8,"top_k":20,"min_p":0}')))
    timeout_sec: float = float(os.environ.get("MEDIC_TIMEOUT_SEC", "300"))
    prompt_file: Path = Path(os.environ.get("MEDIC_PROMPT_FILE", str(PROMPT_FILE)))

    @property
    def key(self) -> str | None:
        return Path(os.path.expanduser(self.key_file)).read_text().strip() if self.key_file else None

    @property
    def history_chars(self) -> int:
        """Characters of history that fit beside the system prompt and the answer."""
        return int((self.ctx_tokens - self.max_tokens) * CHARS_PER_TOKEN * 0.85)


@dataclass
class Conversation:
    messages: list[dict] = field(default_factory=list)
    updated: float = field(default_factory=time.monotonic)


def visible(raw: str) -> str:
    """The part of a streamed answer that may be shown: thinking blocks removed, an open one or a partial tag held back."""
    out = THINK_RE.sub("", raw)
    i = out.find("<think>")
    if i >= 0:
        return out[:i]
    for k in range(min(6, len(out)), 0, -1):  # a tag may arrive split across chunks
        if "<think>".startswith(out[-k:]):
            return out[:-k]
    return out


def trim(messages: list[dict], budget_chars: int) -> list[dict]:
    """Drop the oldest turns until the history fits; the newest user message always stays."""
    kept = list(messages)
    while len(kept) > 1 and sum(len(m["content"]) for m in kept) > budget_chars:
        kept = kept[1:]
    if kept and len(kept[-1]["content"]) > budget_chars:
        kept[-1] = {**kept[-1], "content": kept[-1]["content"][-budget_chars:]}
    return kept


class Pipeline:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or Settings()
        self.system = self.s.prompt_file.read_text().strip()
        self.conversations: dict[str, Conversation] = {}
        self.lock = threading.Lock()
        self.client = httpx.Client(timeout=httpx.Timeout(self.s.timeout_sec, connect=10),
                                   headers={"Authorization": f"Bearer {self.s.key}"} if self.s.key else {})

    def model_name(self) -> str:
        r = self.client.get(f"{self.s.model_url}/models", timeout=10)
        r.raise_for_status()
        return r.json()["data"][0]["id"]

    def expire(self) -> None:
        cutoff = time.monotonic() - self.s.ttl_sec
        with self.lock:
            for cid in [c for c, v in self.conversations.items() if v.updated < cutoff]:
                del self.conversations[cid]

    def forget(self, conversation: str) -> bool:
        with self.lock:
            return self.conversations.pop(conversation, None) is not None

    def _prepare(self, conversation: str, text: str) -> list[dict]:
        self.expire()
        with self.lock:
            conv = self.conversations.setdefault(conversation, Conversation())
            history = trim(conv.messages + [{"role": "user", "content": text}], self.s.history_chars)
        return [{"role": "system", "content": self.system}] + history

    def _record(self, conversation: str, text: str, answer: str, issues: list[str]) -> None:
        with self.lock:
            conv = self.conversations.setdefault(conversation, Conversation())
            conv.messages.append({"role": "user", "content": text})
            if answer and "truncated" not in issues:
                conv.messages.append({"role": "assistant", "content": answer})
            conv.updated = time.monotonic()

    def stream(self, conversation: str, text: str) -> Iterator[dict]:
        """Yields {"delta": str} chunks, then one {"done": {answer, model, seconds, issues, tokens, tps}}."""
        messages = self._prepare(conversation, text)
        body = {"messages": messages, "stream": True, "max_tokens": self.s.max_tokens, **self.s.sampling}
        t0 = time.monotonic()
        parts: list[str] = []
        finish = None
        timings: dict = {}
        model = "?"
        raw = ""
        emitted = 0
        with self.client.stream("POST", f"{self.s.model_url}/chat/completions", json=body) as r:
            if r.status_code != 200:
                r.read()
                raise RuntimeError(f"model server answered {r.status_code}: {r.text[:200]}")
            for line in r.iter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                d = json.loads(line[6:])
                model = d.get("model", model)
                timings = d.get("timings") or timings
                for ch in d.get("choices", []):
                    finish = ch.get("finish_reason") or finish
                    raw += ch.get("delta", {}).get("content") or ""
                shown = visible(raw)
                if len(shown) > emitted:
                    delta = shown[emitted:]
                    emitted = len(shown)
                    parts.append(delta)
                    yield {"delta": delta}
        seconds = time.monotonic() - t0
        if model == "?":
            try:
                model = self.model_name()
            except httpx.HTTPError:
                pass
        answer = THINK_RE.sub("", "".join(parts)).strip()
        issues = []
        if finish == "length":
            issues.append("truncated")
        if not answer:
            issues.append("empty")
        self._record(conversation, text, answer, issues)
        tokens = timings.get("predicted_n")
        tps = timings.get("predicted_per_second")
        log.info("consult conv=%s in=%d out=%d tokens=%s tps=%s s=%.1f model=%s issues=%s",
                 conversation[:8], len(text), len(answer), tokens, f"{tps:.1f}" if tps else None, seconds, model, issues)
        yield {"done": {"answer": answer, "model": model, "seconds": round(seconds, 2), "issues": issues,
                        "tokens": tokens, "tps": round(tps, 1) if tps else None}}

    def consult(self, conversation: str, text: str) -> dict:
        for ev in self.stream(conversation, text):
            if "done" in ev:
                return ev["done"]
        raise RuntimeError("stream ended without a result")
