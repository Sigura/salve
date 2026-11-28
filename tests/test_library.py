import json
import re

import pytest
from fastapi.testclient import TestClient

from fake_server import FakeLLM
from salve.library import Library, NotFound, chunks, unit
from salve.pipeline import Pipeline
from salve.server import create_app
from test_salve import settings

WORDS = ["acromegaly", "pituitary", "diabetes", "metformin", "revolution", "france", "dose", "title"]


def fake_embed(texts, kind):
    """Bag of known words: enough to rank by topic."""
    return [unit([t.lower().count(w) + 1e-3 for w in WORDS]) for t in texts]


def test_chunks_pack_paragraphs():
    text = "a" * 500 + "\n\n" + "b" * 500 + "\n\n" + "c" * 500 + "\n\n" + "d" * 3000
    out = chunks(text, 1200)
    assert out[0] == "a" * 500 + "\n\n" + "b" * 500 and out[1] == "c" * 500
    assert [len(x) for x in out[2:]] == [1200, 1200, 600]


def test_projects_docs_links_on_disk(tmp_path):
    lib = Library(tmp_path, fake_embed)
    assert [p["slug"] for p in lib.projects()] == ["general"]
    a = lib.create_project("Endocrine notes")
    b = lib.create_project("Endocrine notes")
    assert (a["slug"], b["slug"]) == ("endocrine-notes", "endocrine-notes-2")
    lib.add_doc("endocrine-notes", "gh.md", "Acromegaly: pituitary GH excess.")
    lib.add_doc("endocrine-notes", "dm.txt", "Diabetes: metformin first.")
    with pytest.raises(ValueError):
        lib.add_doc("general", "x.pdf", "binary")
    for bad in ("../x", "a/b", ""):
        with pytest.raises(NotFound):
            lib.pdir(bad)
    with pytest.raises(NotFound):
        lib.doc_path("general", "../project.json")
    with pytest.raises(ValueError):
        lib.update_project("general", links=[{"project": "general"}])
    lib.update_project("general", links=[{"project": "endocrine-notes", "doc": "gh.md"}])
    assert lib.context_docs("general") == [("endocrine-notes", "gh.md")]
    lib.update_project("general", links=[{"project": "endocrine-notes"}])
    assert lib.context_docs("general") == [("endocrine-notes", "dm.txt"), ("endocrine-notes", "gh.md")]
    lib.delete_doc("endocrine-notes", "dm.txt")
    assert lib.context_docs("general") == [("endocrine-notes", "gh.md")]
    meta = json.loads((tmp_path / "projects" / "general" / "project.json").read_text())
    assert meta["links"] == [{"project": "endocrine-notes"}]
    assert (tmp_path.stat().st_mode & 0o777) == 0o700


def test_context_whole_or_closest_parts(tmp_path):
    lib = Library(tmp_path, fake_embed)
    lib.add_doc("general", "short.md", "Metformin dose notes.")
    block, sources = lib.context("general", "dose?", 1000)
    assert "Metformin dose notes." in block and sources == [{"project": "general", "doc": "short.md", "part": None}]
    lib.add_doc("general", "long.md", ("France revolution history. " * 40 + "\n\n") * 3 + "Acromegaly pituitary acromegaly.")
    block, sources = lib.context("general", "acromegaly pituitary", 1300, k=1)
    assert sources == [{"project": "general", "doc": "long.md", "part": 3}] and "Acromegaly pituitary" in block
    assert (tmp_path / "projects" / "general" / "index" / "docs" / "long.md.json").exists()
    with pytest.raises(RuntimeError, match="SALVE_EMBED_URL"):
        Library(tmp_path, None).context("general", "acromegaly", 1300)


def test_search_ranks_chats_and_docs(tmp_path):
    lib = Library(tmp_path, fake_embed)
    c1 = lib.new_chat("general")
    lib.update_chat("general", c1["id"], title="Big hands", append=[
        {"role": "user", "content": "acromegaly pituitary?"}, {"role": "assistant", "content": "yes"}])
    c2 = lib.new_chat("general")
    lib.update_chat("general", c2["id"], append=[
        {"role": "user", "content": "metformin diabetes"}, {"role": "assistant", "content": "ok"}])
    lib.add_doc("general", "history.md", "France revolution")
    hits = lib.search("pituitary acromegaly")
    assert (hits[0]["kind"], hits[0]["id"], hits[0]["title"]) == ("chat", c1["id"], "Big hands")
    assert lib.search("revolution in france")[0]["id"] == "history.md"
    lib.update_chat("general", c1["id"], append=[
        {"role": "user", "content": "revolution france revolution"}, {"role": "assistant", "content": "?"}])
    assert c1["id"] in [h["id"] for h in lib.search("revolution france")[:2]]
    lib.update_chat("general", c1["id"], favorite=True)
    assert lib.chats("general")[0]["favorite"] is True and lib.chats("general")[0]["turns"] == 2


def test_api_chat_saves_titles_restores(tmp_path):
    def reply(messages, body):
        if body.get("max_tokens") == 40:
            return "Acromegaly workup."
        users = [m["content"] for m in messages if m["role"] == "user"]
        return f"Turn {len(users)}: {users[-1]}"

    with FakeLLM(reply) as m:
        lib = Library(tmp_path, fake_embed)
        lib.add_doc("general", "notes.md", "Patient notes: pituitary.")
        pipe = Pipeline(settings(m.url))
        c = TestClient(create_app(pipe, library=lib))

        def turn(body):
            with c.stream("POST", "/api/chat", json=body) as s:
                return [json.loads(l[6:]) for l in s.iter_lines() if l.startswith("data: ")]

        ev = turn({"project": "general", "text": "big hands?"})
        cid = ev[0]["chat"]["id"]
        assert re.match(r"^\d{8}-\d{6}-[0-9a-f]{6}$", cid)
        assert ev[1] == {"sources": [{"project": "general", "doc": "notes.md", "part": None}]}
        assert ev[-1] == {"title": "Acromegaly workup"}
        assert "Patient notes: pituitary." in m.requests[0]["messages"][0]["content"]
        saved = c.get(f"/api/chats/general/{cid}").json()
        assert saved["title"] == "Acromegaly workup" and [x["role"] for x in saved["messages"]] == ["user", "assistant"]
        assert saved["messages"][1]["content"] == "Turn 1: big hands?"

        pipe.forget(f"general/{cid}")  # as after a restart: history comes back from the file
        ev = turn({"project": "general", "chat": cid, "text": "and now?"})
        assert ev[-1]["done"]["answer"] == "Turn 2: and now?" and not any("title" in e for e in ev)
        assert c.patch(f"/api/chats/general/{cid}", json={"favorite": True}).json()["favorite"] is True
        assert c.get("/api/chats").json()[0]["turns"] == 2
        assert c.get("/api/search", params={"q": "pituitary"}).json()[0]["id"] in (cid, "notes.md")
        assert c.get("/api/chats/general/../x").status_code == 404
        assert c.get("/api/chats/nope/20260101-000000-abcdef").status_code == 404
        assert c.delete(f"/api/chats/general/{cid}").status_code == 200
        assert c.get("/api/chats").json() == []
