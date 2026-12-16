"""Frozen search for the research eval: every Europe PMC, Crossref and openFDA answer of a run, one file per request
(method and full URL) in a tape folder. `record` answers a request from the tape when it is there and otherwise asks
the live host and keeps the answer, so a request asked twice gets the first answer in every run; `replay` answers
only from the tape and raises TapeMiss for a request it does not hold. Answers of 500 and above are not kept: the
loop's retry asks again and the answer that ends it is kept."""
import base64
import hashlib
import json
from datetime import date
from pathlib import Path

import httpx

from resume import write_atomic


class TapeMiss(Exception):
    """A replayed run asked for something the recording does not hold (its plan or picks differ from the recorded run)."""


def info(folder: Path) -> dict:
    """The tape's record: split and date it was recorded (tape.json)."""
    path = folder / "tape.json"
    return json.loads(path.read_text()) if path.exists() else {}


class Tape(httpx.BaseTransport):
    def __init__(self, folder: Path, mode: str, split: str = "", inner: httpx.BaseTransport | None = None):
        if mode not in ("record", "replay"):
            raise ValueError(f"tape mode {mode!r}: record or replay")
        self.folder, self.mode = folder, mode
        if mode == "replay" and not (folder / "tape.json").exists():
            raise SystemExit(f"no tape at {folder}: record it first (TAPE_MODE=record)")
        if mode == "record" and not (folder / "tape.json").exists():
            folder.mkdir(parents=True, exist_ok=True)
            write_atomic(folder / "tape.json", json.dumps({"split": split, "date": date.today().isoformat()}) + "\n")
        self.inner = inner or httpx.HTTPTransport()

    def path(self, request: httpx.Request) -> Path:
        key = f"{request.method} {request.url}"
        return self.folder / f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.json"

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        path = self.path(request)
        if path.exists():
            d = json.loads(path.read_text())
            return httpx.Response(d["status"], headers={"content-type": d["content_type"]},
                                  content=base64.b64decode(d["body"]), request=request)
        if self.mode == "replay":
            raise TapeMiss(f"{request.method} {request.url}")
        r = self.inner.handle_request(request)
        body = r.read()
        if r.status_code < 500:
            write_atomic(path, json.dumps({"key": f"{request.method} {request.url}", "status": r.status_code,
                                           "content_type": r.headers.get("content-type", ""),
                                           "body": base64.b64encode(body).decode()}) + "\n")
        return httpx.Response(r.status_code, headers={"content-type": r.headers.get("content-type", "")},
                              content=body, request=request)
