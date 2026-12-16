"""The consultation pipeline: system prompt, per-conversation history with a TTL, trimming, thinking stripped.

Shared by the HTTP service (and so by the chat page and the Telegram bot) and by the eval.
Nothing here writes conversation text anywhere; logs carry sizes and timings only.
"""
import json
import logging
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import httpx

from salve.consilium import Consilium, brief, load_calibration, parse_members

log = logging.getLogger("salve")
PROMPT_FILE = Path(__file__).resolve().parents[2] / "salve" / "prompt.md"
CALIBRATION_FILE = Path(__file__).resolve().parents[2] / "salve" / "calibration.json"
ROLES_DIR = Path(__file__).resolve().parents[2] / "salve" / "roles"
CASE_CHARS = 6000
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)
LOAD_POLL_SEC = 2.0
CHARS_PER_TOKEN = 3.5  # conservative for English medical text; the budget is in characters


POLISH_PROMPT = ("Rewrite this question to a doctor so that it can be answered well from the medical literature. "
                 "Make its direction explicit: where it could mean raising or lowering something, or causes or remedies, "
                 "ask about each explicitly. Name the outcome it is about. Where it asks about many factors, ask for a "
                 "list ranked by the strength of the evidence. Keep every detail and example the person gave and add no "
                 "facts. Write it in English. Reply with the rewritten question only.")


@dataclass
class Settings:
    model_url: str = os.environ.get("SALVE_MODEL_URL", "http://127.0.0.1:8087/v1")
    key_file: str | None = os.environ.get("SALVE_MODEL_KEY_FILE")
    ctx_tokens: int = int(os.environ.get("SALVE_CTX", "16384"))
    max_tokens: int = int(os.environ.get("SALVE_MAX_TOKENS", "2500"))
    ttl_sec: int = int(os.environ.get("SALVE_TTL_SEC", str(12 * 3600)))
    sampling: dict = field(default_factory=lambda: json.loads(os.environ.get("SALVE_SAMPLING", '{"temperature":0.7,"top_p":0.8,"top_k":20,"min_p":0}')))
    timeout_sec: float = float(os.environ.get("SALVE_TIMEOUT_SEC", "300"))
    prompt_file: Path = Path(os.environ.get("SALVE_PROMPT_FILE", str(PROMPT_FILE)))
    ddx: bool = os.environ.get("SALVE_DDX", "1") != "0"
    consilium: bool = os.environ.get("SALVE_CONSILIUM", "1") != "0"
    calibration_file: Path = Path(os.environ.get("SALVE_CALIBRATION", str(CALIBRATION_FILE)))
    merge_url: str | None = os.environ.get("SALVE_MERGE_URL")
    panel: str = os.environ.get("SALVE_PANEL", "")
    panel_timeout_sec: float = float(os.environ.get("SALVE_PANEL_TIMEOUT_SEC", "20"))
    research_writer: str = os.environ.get("SALVE_RESEARCH_WRITER", "")
    research_first: bool = os.environ.get("SALVE_RESEARCH_FIRST", "1") != "0"
    load_timeout_sec: float = float(os.environ.get("SALVE_LOAD_TIMEOUT_SEC", "600"))
    wait_restart: bool = os.environ.get("SALVE_WAIT_RESTART", "0") == "1"
    roles_dir: Path = Path(os.environ.get("SALVE_ROLES_DIR", str(ROLES_DIR)))
    dose_check: bool = os.environ.get("SALVE_DOSE_CHECK", "0") == "1"
    fast_check: bool = os.environ.get("SALVE_FAST_CHECK", "0") == "1"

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


def load_roles(d: Path) -> dict[str, str]:
    """Consultation stances: name -> the file's text, whose first line is a one-line description."""
    return {p.stem: p.read_text().strip() for p in sorted(d.glob("*.md"))}


def loading(e: Exception) -> bool:
    """The model server refused because it is loading the weights (waking from sleep): wait, then ask again."""
    return "503" in str(e)[:40] and "Loading model" in str(e)


def trim(messages: list[dict], budget_chars: int) -> list[dict]:
    """Drop the oldest turns until the history fits; the newest user message always stays."""
    kept = list(messages)
    while len(kept) > 1 and sum(len(m["content"]) for m in kept) > budget_chars:
        kept = kept[1:]
    if kept and len(kept[-1]["content"]) > budget_chars:
        kept[-1] = {**kept[-1], "content": kept[-1]["content"][-budget_chars:]}
    return kept


class WaitRestart(httpx.BaseTransport):
    """A request to the model server that it drops or refuses waits for /health, then goes once more: serve.sh with
    SERVE_DEV=auto starts llama-server again on a GPU with room when a wake from sleep fails for lack of memory."""

    def __init__(self, inner: httpx.BaseTransport, model_url: str, timeout_sec: float):
        self.inner, self.timeout_sec = inner, timeout_sec
        self.base = model_url.rstrip("/").removesuffix("/v1")

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        try:
            return self.inner.handle_request(request)
        except (httpx.ConnectError, httpx.RemoteProtocolError) as e:
            if not str(request.url).startswith(self.base):
                raise
            log.warning("model server %s: %s; waiting for it to come back", type(e).__name__, str(e)[:200])
            t0 = time.monotonic()
            while True:
                try:
                    r = self.inner.handle_request(httpx.Request("GET", self.base + "/health",
                                                                 extensions={"timeout": httpx.Timeout(10).as_dict()}))
                    r.read()
                    if r.status_code in (200, 404):
                        break
                except (httpx.ConnectError, httpx.RemoteProtocolError):
                    pass
                if time.monotonic() - t0 > self.timeout_sec:
                    raise
                time.sleep(LOAD_POLL_SEC)
            log.info("model server back after %.0f s; sending the request again", time.monotonic() - t0)
            return self.inner.handle_request(request)

    def close(self) -> None:
        self.inner.close()


class Pipeline:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or Settings()
        self.system = self.s.prompt_file.read_text().strip()
        self.conversations: dict[str, Conversation] = {}
        self.last_load_sec: float | None = None
        self.lock = threading.Lock()
        transport = WaitRestart(httpx.HTTPTransport(), self.s.model_url, self.s.load_timeout_sec) \
            if self.s.wait_restart else None
        self.client = httpx.Client(timeout=httpx.Timeout(self.s.timeout_sec, connect=10), transport=transport,
                                   headers={"Authorization": f"Bearer {self.s.key}"} if self.s.key else {})
        self.consilium = Consilium(self.client, self.s.model_url, self.s.merge_url,
                                   load_calibration(self.s.calibration_file), parse_members(self.s.panel),
                                   self.s.panel_timeout_sec)
        self.dose = None
        if self.s.dose_check:
            from salve.dose import DoseCheck  # salve.dose imports salve.research, which imports this module
            self.dose = DoseCheck(httpx.Client(timeout=httpx.Timeout(30, connect=10)))

    def model_name(self) -> str:
        r = self.client.get(f"{self.s.model_url}/models", timeout=10)
        r.raise_for_status()
        return r.json()["data"][0]["id"]

    def wait_loaded(self) -> Iterator[dict]:
        """While the model server answers 503 (loading the weights), {"loading": {"seconds", "expected"}} every
        LOAD_POLL_SEC; `expected` is how long the last load took, None before the first. Returns once it is up."""
        url = self.s.model_url.rstrip("/").removesuffix("/v1") + "/health"
        t0 = time.monotonic()
        waited = False
        while True:
            r = self.client.get(url, timeout=10)
            if r.status_code == 404:  # a server without llama-server's /health: its own 503s still come back below
                return
            if r.status_code == 200:
                if waited:
                    self.last_load_sec = time.monotonic() - t0
                    log.info("model loaded after %.0f s", self.last_load_sec)
                return
            seconds = time.monotonic() - t0
            if r.status_code != 503 or seconds > self.s.load_timeout_sec:
                raise RuntimeError(f"model server answered {r.status_code} after {seconds:.0f} s: {r.text[:200]}")
            waited = True
            yield {"loading": {"seconds": round(seconds),
                               "expected": round(self.last_load_sec) if self.last_load_sec else None}}
            time.sleep(LOAD_POLL_SEC)

    def expire(self) -> None:
        cutoff = time.monotonic() - self.s.ttl_sec
        with self.lock:
            for cid in [c for c, v in self.conversations.items() if v.updated < cutoff]:
                del self.conversations[cid]

    def forget(self, conversation: str) -> bool:
        with self.lock:
            return self.conversations.pop(conversation, None) is not None

    def restore(self, conversation: str, messages: list[dict]) -> None:
        """Seed a conversation from a saved chat when it is not in memory (after a restart or the TTL)."""
        with self.lock:
            if conversation not in self.conversations:
                self.conversations[conversation] = Conversation(
                    [{"role": m["role"], "content": m["content"]} for m in messages])

    def roles(self) -> dict[str, str]:
        """Read on each call: a role file added or edited counts without a restart."""
        return load_roles(self.s.roles_dir)

    def stance(self, role: str) -> str:
        roles = self.roles()
        if role not in roles:
            raise ValueError(f"unknown role {role!r}; roles: {', '.join(roles)}")
        return "\n\n## Consultation stance\n" + roles[role]

    def title(self, question: str, answer: str) -> str:
        """A short name for a chat from its first exchange."""
        body = {"messages": [{"role": "user", "content":
                              "Name this conversation in at most six words. Reply with the name only, no quotes.\n\n"
                              f"Question: {question[:1500]}\n\nAnswer: {answer[:1500]}"}],
                "max_tokens": 40, "temperature": 0.3, "chat_template_kwargs": {"enable_thinking": False}}
        r = self.client.post(f"{self.s.model_url}/chat/completions", json=body, timeout=60)
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        name = THINK_RE.sub("", msg.get("content") or "").strip().splitlines()
        return name[0].strip(" \"'*#.").strip()[:80] if name else ""

    def translate(self, text: str, language: str = "English") -> str:
        """The text in `language`, by the doctor model (medical terms kept exact)."""
        body = {"messages": [{"role": "user", "content":
                              f"Translate this message into {language}. Keep medical terms, drug names, doses and numbers "
                              "exact. Reply with the translation only.\n\n" + text}],
                "max_tokens": max(200, len(text)), "temperature": 0.1,
                "chat_template_kwargs": {"enable_thinking": False}}
        r = self.client.post(f"{self.s.model_url}/chat/completions", json=body, timeout=120)
        r.raise_for_status()
        return THINK_RE.sub("", r.json()["choices"][0]["message"].get("content") or "").strip()

    def polish(self, question: str) -> str:
        """The question rewritten by the doctor so the literature and the doctor can answer it well."""
        body = {"messages": [{"role": "user", "content": POLISH_PROMPT + "\n\n" + question}],
                "max_tokens": max(400, len(question)), "temperature": 0.1,
                "chat_template_kwargs": {"enable_thinking": False}}
        r = self.client.post(f"{self.s.model_url}/chat/completions", json=body, timeout=120)
        r.raise_for_status()
        return THINK_RE.sub("", r.json()["choices"][0]["message"].get("content") or "").strip()

    def _prepare(self, conversation: str, text: str, reserve: int = 0) -> list[dict]:
        self.expire()
        with self.lock:
            conv = self.conversations.setdefault(conversation, Conversation())
            history = trim(conv.messages + [{"role": "user", "content": text}], self.s.history_chars - reserve)
        return [{"role": "system", "content": self.system}] + history

    def _record(self, conversation: str, text: str, answer: str, issues: list[str]) -> None:
        with self.lock:
            conv = self.conversations.setdefault(conversation, Conversation())
            conv.messages.append({"role": "user", "content": text})
            if answer and "truncated" not in issues:
                conv.messages.append({"role": "assistant", "content": answer})
            conv.updated = time.monotonic()

    def case_text(self, conversation: str, text: str) -> str:
        """What the structured pass reads: every user turn of the conversation so far, the newest last."""
        with self.lock:
            conv = self.conversations.get(conversation)
            turns = [m["content"] for m in conv.messages if m["role"] == "user"] if conv else []
        return "\n\n".join(turns + [text])[-CASE_CHARS:]

    def ladder(self, conversation: str, text: str, panel: bool, retry: bool = True) -> Iterator[dict]:
        """Trace events, then {"ddx": result} (None when it is not a diagnostic question or the pass failed)."""
        try:
            yield from self.consilium.run(self.case_text(conversation, text), panel=panel)
        except (httpx.HTTPError, RuntimeError) as e:
            if retry and loading(e):
                yield from self.wait_loaded()
                yield from self.ladder(conversation, text, panel, retry=False)
                return
            log.warning("ddx failed: %s: %s", type(e).__name__, str(e)[:200])
            yield {"trace": {"step": "ddx", "error": f"{type(e).__name__}: {str(e)[:200]}"}}
            yield {"ddx": None}

    def stream(self, conversation: str, text: str, mode: str | None = None, context: str = "",
               role: str | None = None) -> Iterator[dict]:
        """Yields the ladder's {"trace"} and {"ddx"} events (mode "ladder" or "panel"; "off" skips it), then
        {"delta": str} chunks, then one {"done": {answer, model, seconds, issues, tokens, tps, ddx}}.
        `context` (project documents) is added to the system prompt; `role` (a file of salve/roles) adds its stance
        before them, for the prose answer only (ValueError for an unknown one)."""
        stance = self.stance(role) if role else ""
        mode = mode or (("panel" if self.s.consilium and self.s.panel else "ladder") if self.s.ddx else "off")
        result = None
        yield from self.wait_loaded()
        if mode != "off":
            for ev in self.ladder(conversation, text, panel=mode == "panel"):
                if "ddx" in ev:
                    result = ev["ddx"]
                yield ev
        messages = self._prepare(conversation, text, len(context) + len(stance))
        if stance:
            messages[0] = {**messages[0], "content": messages[0]["content"] + stance}
        if context:
            messages[0] = {**messages[0], "content": messages[0]["content"] + "\n\n" + context}
        if result:
            messages[0] = {**messages[0], "content": messages[0]["content"] + "\n\n" + brief(result)}
        body = {"messages": messages, "stream": True, "max_tokens": self.s.max_tokens, **self.s.sampling}
        t0 = time.monotonic()
        parts: list[str] = []
        finish = None
        timings: dict = {}
        model = "?"
        raw = ""
        emitted = 0
        for attempt in range(2):
            r = self.client.send(self.client.build_request("POST", f"{self.s.model_url}/chat/completions", json=body),
                                 stream=True)
            if r.status_code == 200:
                break
            r.read()
            r.close()
            e = RuntimeError(f"model server answered {r.status_code}: {r.text[:200]}")
            if attempt or not loading(e):
                raise e
            yield from self.wait_loaded()
            t0 = time.monotonic()
        try:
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
        finally:
            r.close()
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
        if self.dose is not None and not issues:
            answer = yield from self.dose.run(answer, lambda prompt: self.revise(messages, answer, prompt),
                                              rewrite=not stance)
        if self.s.fast_check and not issues:
            answer = yield from self.fast_check(messages, answer, result)
        self._record(conversation, text, answer, issues)
        tokens = timings.get("predicted_n")
        tps = timings.get("predicted_per_second")
        log.info("consult conv=%s in=%d out=%d tokens=%s tps=%s s=%.1f model=%s issues=%s",
                 conversation[:8], len(text), len(answer), tokens, f"{tps:.1f}" if tps else None, seconds, model, issues)
        yield {"done": {"answer": answer, "model": model, "seconds": round(seconds, 2), "issues": issues,
                        "tokens": tokens, "tps": round(tps, 1) if tps else None, "ddx": result}}

    def fast_check(self, messages: list[dict], answer: str, ddx: dict | None) -> Iterator[dict]:
        """salve.dose's fast check: on a problem the doctor rewrites once; an emergency still not leading is put first
        by code."""
        from salve.dose import FAST_PROMPT, emergency_lead, fast_problems
        found = fast_problems(answer, ddx)
        kinds = [p["kind"] for p in found]
        if not found:
            yield {"trace": {"step": "fast check", "before": [], "after": []}}
            return answer
        try:
            revised = self.revise(messages, answer, FAST_PROMPT + "\n".join(f"- {p['text']}" for p in found)).strip()
        except RuntimeError as e:  # a cut rewrite: the answer stays, the emergency line still goes first
            log.warning("fast check rewrite failed: %s", e)
            revised = ""
        answer = revised or answer
        after = [p["kind"] for p in fast_problems(answer, ddx)]
        if "emergency" in after:
            answer = emergency_lead(ddx) + "\n\n" + answer
        yield {"trace": {"step": "fast check", "before": kinds, "after": after, "rewritten": bool(revised)}}
        return answer

    def revise(self, messages: list[dict], answer: str, prompt: str) -> str:
        """The answer rewritten by the doctor on `prompt`, in the same conversation; thinking stripped."""
        body = {"messages": messages + [{"role": "assistant", "content": answer}, {"role": "user", "content": prompt}],
                "max_tokens": self.s.max_tokens, **self.s.sampling}
        r = self.client.post(f"{self.s.model_url}/chat/completions", json=body)
        r.raise_for_status()
        choice = r.json()["choices"][0]
        if choice.get("finish_reason") == "length":
            raise RuntimeError("the revision was cut off")
        return visible(choice["message"]["content"] or "")

    def first_answer(self, text: str) -> str | None:
        """The ordinary answer to a /research question, sent before the research one and kept in no chat; None when
        SALVE_RESEARCH_FIRST=0, empty or failed."""
        if not self.s.research_first:
            return None
        conv = f"first/{secrets.token_hex(6)}"
        try:
            return self.consult(conv, text)["answer"] or None
        except (httpx.HTTPError, RuntimeError) as e:
            log.warning("first answer failed: %s", type(e).__name__)
            return None
        finally:
            self.forget(conv)

    def consult(self, conversation: str, text: str, mode: str | None = None, role: str | None = None) -> dict:
        for ev in self.stream(conversation, text, mode, role=role):
            if "done" in ev:
                return ev["done"]
        raise RuntimeError("stream ended without a result")
