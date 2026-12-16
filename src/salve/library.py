"""Saved chats for the chat page: projects as folders, chats and documents as files, embeddings in sidecar files.

    <data>/projects/<slug>/project.json        {"name", "created", "links": [{"project", "doc"?}]}
    <data>/projects/<slug>/docs/<file>         documents (plain text or Markdown), added on the page or copied in
    <data>/projects/<slug>/chats/<id>.json     {"id", "title", "favorite", "created", "updated", "messages"}
    <data>/projects/<slug>/index/docs/<file>.json, index/chats/<id>.json   chunks with their vectors
    <data>/telegram.json                        the bot's topics: {"<chat>/<topic>": {"project", "chat"}}

A link puts another project's documents (one, or all when "doc" is missing) into this project's context.
The chat page and the Telegram bot use this; /consult stays in memory only.
"""
import json
import math
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
CHAT_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")
DOC_RE = re.compile(r"^[\w][\w .-]{0,120}$")
DOC_SUFFIXES = (".md", ".txt")
CHUNK_CHARS = 1200
DEFAULT_PROJECT = "general"

Embed = Callable[[list[str], str], list[list[float]]]  # (texts, "query" | "document") -> unit vectors


@dataclass
class Embedder:
    """llama-server --embedding (OpenAI /v1/embeddings). The prefixes are nomic-embed-text's task prefixes."""
    url: str
    model: str = "embed"
    query_prefix: str = "search_query: "
    doc_prefix: str = "search_document: "
    timeout_sec: float = 60

    def __call__(self, texts: list[str], kind: str) -> list[list[float]]:
        prefix = self.query_prefix if kind == "query" else self.doc_prefix
        out: list[list[float]] = []
        for i in range(0, len(texts), 32):
            r = httpx.post(f"{self.url}/embeddings", timeout=self.timeout_sec,
                           json={"model": self.model, "input": [prefix + t for t in texts[i:i + 32]]})
            r.raise_for_status()
            out += [unit(d["embedding"]) for d in sorted(r.json()["data"], key=lambda d: d["index"])]
        return out


def unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def chunks(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Paragraphs packed into chunks of at most `size` characters; a longer paragraph is cut."""
    out, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        while len(para) > size:
            if cur:
                out.append(cur)
                cur = ""
            out.append(para[:size])
            para = para[size:]
        if not para:
            continue
        if cur and len(cur) + 2 + len(para) > size:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        out.append(cur)
    return out


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:63].strip("-")
    return s or "project"


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


class NotFound(KeyError):
    pass


class Library:
    def __init__(self, root: Path, embed: Embed | None = None):
        self.root = Path(root)
        self.embed = embed
        self.lock = threading.RLock()
        (self.root / "projects").mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.root, 0o700)
        if not (self.root / "projects" / DEFAULT_PROJECT).exists():
            self.create_project("General")

    # projects

    def pdir(self, slug: str) -> Path:
        if not SLUG_RE.match(slug or ""):
            raise NotFound(f"bad project name {slug!r}")
        d = self.root / "projects" / slug
        if not (d / "project.json").exists():
            raise NotFound(f"no project {slug}")
        return d

    def projects(self) -> list[dict]:
        out = []
        for f in sorted((self.root / "projects").glob("*/project.json")):
            meta = json.loads(f.read_text())
            out.append({"slug": f.parent.name, **meta, "docs": self.docs(f.parent.name)})
        return out

    def project(self, slug: str) -> dict:
        d = self.pdir(slug)
        return {"slug": slug, **json.loads((d / "project.json").read_text()), "docs": self.docs(slug)}

    def create_project(self, name: str) -> dict:
        name = name.strip()[:80]
        if not name:
            raise ValueError("a project needs a name")
        with self.lock:
            base = slugify(name)
            slug, n = base, 2
            while (self.root / "projects" / slug).exists():
                slug, n = f"{base[:58]}-{n}", n + 1
            d = self.root / "projects" / slug
            for sub in ("docs", "chats"):
                (d / sub).mkdir(parents=True, mode=0o700)
            write_json(d / "project.json", {"name": name, "created": time.time(), "links": []})
        return self.project(slug)

    def update_project(self, slug: str, name: str | None = None, links: list[dict] | None = None) -> dict:
        with self.lock:
            d = self.pdir(slug)
            meta = json.loads((d / "project.json").read_text())
            if name is not None and name.strip():
                meta["name"] = name.strip()[:80]
            if links is not None:
                clean = []
                for ln in links:
                    other = ln.get("project")
                    if other == slug:
                        raise ValueError("a project cannot link to itself")
                    self.pdir(other)
                    item = {"project": other}
                    if ln.get("doc"):
                        self.doc_path(other, ln["doc"])
                        item["doc"] = ln["doc"]
                    if item not in clean:
                        clean.append(item)
                meta["links"] = clean
            write_json(d / "project.json", meta)
        return self.project(slug)

    # documents

    def doc_path(self, slug: str, name: str) -> Path:
        if not DOC_RE.match(name or "") or name.startswith("."):
            raise NotFound(f"bad document name {name!r}")
        p = self.pdir(slug) / "docs" / name
        if not p.is_file():
            raise NotFound(f"no document {name} in {slug}")
        return p

    def docs(self, slug: str) -> list[dict]:
        d = self.root / "projects" / slug / "docs"
        return [{"name": p.name, "size": p.stat().st_size, "modified": p.stat().st_mtime}
                for p in sorted(d.iterdir()) if p.is_file() and p.suffix.lower() in DOC_SUFFIXES
                and not p.name.startswith(".")] if d.is_dir() else []

    def add_doc(self, slug: str, name: str, text: str) -> dict:
        name = Path(name).name
        if Path(name).suffix.lower() not in DOC_SUFFIXES:
            raise ValueError(f"only {', '.join(DOC_SUFFIXES)} documents are read")
        if not DOC_RE.match(name) or name.startswith("."):
            raise ValueError(f"bad document name {name!r}")
        with self.lock:
            p = self.pdir(slug) / "docs" / name
            p.write_text(text)
        return {"name": name, "size": p.stat().st_size}

    def delete_doc(self, slug: str, name: str) -> None:
        with self.lock:
            self.doc_path(slug, name).unlink()
            (self.pdir(slug) / "index" / "docs" / f"{name}.json").unlink(missing_ok=True)

    def context_docs(self, slug: str) -> list[tuple[str, str]]:
        """(project, doc) pairs whose text belongs to this project's context: its own, then the linked ones."""
        pairs = [(slug, d["name"]) for d in self.docs(slug)]
        for ln in self.project(slug)["links"]:
            try:
                names = [ln["doc"]] if ln.get("doc") else [d["name"] for d in self.docs(ln["project"])]
                for n in names:
                    self.doc_path(ln["project"], n)
                    if (ln["project"], n) not in pairs:
                        pairs.append((ln["project"], n))
            except NotFound:
                continue  # the linked project or document was removed; the link shows as broken on the page
        return pairs

    # chats

    def chat_path(self, slug: str, chat_id: str) -> Path:
        if not CHAT_RE.match(chat_id or ""):
            raise NotFound(f"bad chat id {chat_id!r}")
        p = self.pdir(slug) / "chats" / f"{chat_id}.json"
        if not p.exists():
            raise NotFound(f"no chat {chat_id} in {slug}")
        return p

    def chats(self, slug: str | None = None) -> list[dict]:
        out = []
        slugs = [slug] if slug else [p["slug"] for p in self.projects()]
        for s in slugs:
            for f in (self.pdir(s) / "chats").glob("*.json"):
                c = json.loads(f.read_text())
                out.append({"project": s, "id": c["id"], "title": c["title"], "favorite": c["favorite"],
                            "created": c["created"], "updated": c["updated"], "turns": len(c["messages"]) // 2})
        return sorted(out, key=lambda c: c["updated"], reverse=True)

    def chat(self, slug: str, chat_id: str) -> dict:
        return {"project": slug, **json.loads(self.chat_path(slug, chat_id).read_text())}

    def new_chat(self, slug: str) -> dict:
        with self.lock:
            d = self.pdir(slug) / "chats"
            now = time.time()
            cid = time.strftime("%Y%m%d-%H%M%S", time.localtime(now)) + "-" + secrets.token_hex(3)
            c = {"id": cid, "title": "", "favorite": False, "created": now, "updated": now, "messages": []}
            write_json(d / f"{cid}.json", c)
        return {"project": slug, **c}

    def update_chat(self, slug: str, chat_id: str, title: str | None = None, favorite: bool | None = None,
                    append: list[dict] | None = None) -> dict:
        with self.lock:
            p = self.chat_path(slug, chat_id)
            c = json.loads(p.read_text())
            if title is not None:
                c["title"] = title.strip()[:120]
            if favorite is not None:
                c["favorite"] = bool(favorite)
            if append:
                c["messages"] += append
                c["updated"] = time.time()
            write_json(p, c)
        return {"project": slug, **c}

    def append_turn(self, slug: str, chat_id: str, text: str, panel: bool, done: dict, sources: list[dict],
                    **extra) -> dict:
        """Save one question and the pipeline's {"done"} answer to a chat; `extra` goes on the answer."""
        now = time.time()
        return self.update_chat(slug, chat_id, append=[
            {"role": "user", "content": text, "ts": now, "panel": panel},
            {"role": "assistant", "content": done["answer"], "ts": now, "model": done["model"],
             "seconds": done["seconds"], "tps": done["tps"], "issues": done["issues"], "ddx": done["ddx"],
             "sources": sources, **extra}])

    def amend_answer(self, slug: str, chat_id: str, answer: int, text: str, telegram: int) -> None:
        """Add `text` to the answer at index `answer`, and the Telegram message that showed it."""
        with self.lock:
            p = self.chat_path(slug, chat_id)
            c = json.loads(p.read_text())
            m = c["messages"][answer]
            m["content"] += text
            m["telegram"] = m.get("telegram", []) + [telegram]
            c["updated"] = time.time()
            write_json(p, c)

    def remove_turn(self, slug: str, chat_id: str, answer: int) -> None:
        """Remove the answer at index `answer` of a chat's messages, with its question."""
        with self.lock:
            p = self.chat_path(slug, chat_id)
            c = json.loads(p.read_text())
            m = c["messages"]
            start = answer - 1 if answer and m[answer - 1]["role"] == "user" else answer
            del m[start:answer + 1]
            c["updated"] = time.time()
            write_json(p, c)

    def rate_answer(self, slug: str, chat_id: str, answer: int, rating: str | None) -> None:
        """Set the user's rating (👍 or 👎) on the answer at index `answer`; None takes it off."""
        with self.lock:
            p = self.chat_path(slug, chat_id)
            c = json.loads(p.read_text())
            m = c["messages"][answer]
            if rating:
                m["rating"] = rating
            else:
                m.pop("rating", None)
            write_json(p, c)

    def delete_chat(self, slug: str, chat_id: str) -> None:
        with self.lock:
            self.chat_path(slug, chat_id).unlink()
            (self.pdir(slug) / "index" / "chats" / f"{chat_id}.json").unlink(missing_ok=True)

    # embeddings

    def _need_embed(self) -> Embed:
        if not self.embed:
            raise RuntimeError("search needs embeddings: set SALVE_EMBED_URL (scripts/serve_embed.sh)")
        return self.embed

    def _index(self, idx: Path, source_mtime: float, texts: Callable[[], list[str]]) -> list[dict]:
        """Chunks with vectors from the sidecar, rebuilt when the source changed since it was written."""
        if idx.exists():
            data = json.loads(idx.read_text())
            if data["mtime"] == source_mtime:
                return data["chunks"]
        parts = texts()
        vecs = self._need_embed()(parts, "document") if parts else []
        data = {"mtime": source_mtime, "chunks": [{"text": t, "v": v} for t, v in zip(parts, vecs)]}
        write_json(idx, data)
        return data["chunks"]

    def doc_chunks(self, slug: str, name: str) -> list[dict]:
        p = self.doc_path(slug, name)
        return self._index(self.pdir(slug) / "index" / "docs" / f"{name}.json", p.stat().st_mtime,
                           lambda: chunks(p.read_text(errors="replace")))

    def chat_chunks(self, slug: str, chat_id: str) -> list[dict]:
        p = self.chat_path(slug, chat_id)

        def texts():
            c = json.loads(p.read_text())
            m = c["messages"]
            # one chunk per exchange: the question and the start of the answer
            return [(f"{c['title']}\n" if c["title"] else "") + m[i]["content"][:800] + "\n\n"
                    + (m[i + 1]["content"][:400] if i + 1 < len(m) else "")
                    for i in range(0, len(m), 2) if m[i]["role"] == "user"]
        return self._index(self.pdir(slug) / "index" / "chats" / f"{chat_id}.json", p.stat().st_mtime, texts)

    def search(self, query: str, slug: str | None = None, limit: int = 20) -> list[dict]:
        """Chats and documents ranked by cosine similarity to the query, best chunk per item."""
        q = self._need_embed()([query], "query")[0]
        best: dict[tuple, dict] = {}
        slugs = [slug] if slug else [p["slug"] for p in self.projects()]
        with self.lock:
            for s in slugs:
                items = [("chat", c["id"], c["title"] or "(untitled)", self.chat_chunks(s, c["id"])) for c in self.chats(s)]
                items += [("doc", d["name"], d["name"], self.doc_chunks(s, d["name"])) for d in self.docs(s)]
                for kind, key, title, cs in items:
                    for ch in cs:
                        score = dot(q, ch["v"])
                        k = (s, kind, key)
                        if k not in best or score > best[k]["score"]:
                            best[k] = {"project": s, "kind": kind, "id": key, "title": title,
                                       "score": round(score, 4), "snippet": ch["text"][:240]}
        return sorted(best.values(), key=lambda r: r["score"], reverse=True)[:limit]

    def context(self, slug: str, query: str, budget_chars: int, k: int = 6) -> tuple[str, list[dict]]:
        """The documents block for the system prompt and the sources it used. All documents go in whole when
        they fit the budget; otherwise the k chunks closest to the query (that needs embeddings)."""
        pairs = self.context_docs(slug)
        if not pairs:
            return "", []
        texts = {(s, n): self.doc_path(s, n).read_text(errors="replace") for s, n in pairs}
        if sum(len(t) for t in texts.values()) <= budget_chars:
            picked = [(s, n, None, t) for (s, n), t in texts.items()]
        else:
            q = self._need_embed()([query], "query")[0]
            with self.lock:
                scored = [(dot(q, ch["v"]), s, n, i, ch["text"]) for s, n in pairs
                          for i, ch in enumerate(self.doc_chunks(s, n))]
            scored.sort(key=lambda x: x[0], reverse=True)
            picked, used = [], 0
            for _, s, n, i, t in scored[:k]:
                if used + len(t) > budget_chars:
                    break
                picked.append((s, n, i, t))
                used += len(t)
        block = "\n\n".join(f"### {n} (project {s}{'' if i is None else f', part {i + 1}'})\n{t.strip()}"
                            for s, n, i, t in picked)
        sources = [{"project": s, "doc": n, "part": None if i is None else i + 1} for s, n, i, _ in picked]
        return ("Project documents (the user's own files; use them where they bear on the question and say which "
                "one you used):\n\n" + block), sources
