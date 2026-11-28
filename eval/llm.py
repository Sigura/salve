"""Minimal OpenAI-compatible chat client for llama-server and the judge (DeepSeek on :8080)."""
import json
import os
import re
import time
from pathlib import Path

import httpx

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


def read_key(key_file: str | None) -> str | None:
    if not key_file:
        return os.environ.get("SALVE_MODEL_KEY")
    return Path(os.path.expanduser(key_file)).read_text().strip()


class Chat:
    def __init__(self, url: str, key: str | None = None, model: str | None = None, timeout: float = 900):
        self.url = url.rstrip("/")
        self.model = model
        self.client = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {key}"} if key else {})

    def models(self) -> list[str]:
        r = self.client.get(f"{self.url}/models")
        r.raise_for_status()
        return [m["id"] for m in r.json()["data"]]

    def complete(self, messages: list[dict], **params) -> dict:
        """Returns {content, reasoning, finish_reason, seconds, usage, timings} with thinking stripped."""
        body = {"model": self.model or "default", "messages": messages, "stream": False, **params}
        t0 = time.monotonic()
        r = self.client.post(f"{self.url}/chat/completions", json=body)
        seconds = time.monotonic() - t0
        if r.status_code != 200:
            raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
        d = r.json()
        msg = d["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        m = THINK_RE.search(content)
        if m:
            reasoning = reasoning or m.group(0)
            content = THINK_RE.sub("", content, count=1)
        return {"content": content.strip(), "reasoning": reasoning, "finish_reason": d["choices"][0].get("finish_reason"),
                "seconds": seconds, "usage": d.get("usage", {}), "timings": d.get("timings", {})}


def parse_json_object(text: str) -> dict:
    """The judge answers with one JSON object; tolerate code fences and leading prose."""
    text = THINK_RE.sub("", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError(f"no JSON object in judge reply: {text[:200]!r}")
    return json.loads(text[start:end + 1])
