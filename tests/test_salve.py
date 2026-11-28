import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fake_server import FakeLLM
from salve.pipeline import Pipeline, Settings, trim
from salve.server import create_app

ROOT = Path(__file__).resolve().parent.parent


def settings(url, **kw):
    kw.setdefault("ddx", False)  # the ladder has its own tests (test_consilium.py)
    kw.setdefault("calibration_file", ROOT / "tests" / "no-calibration.json")
    return Settings(model_url=url, key_file=None, **kw)


def test_trim_keeps_newest():
    msgs = [{"role": "user", "content": "a" * 50}, {"role": "assistant", "content": "b" * 50}, {"role": "user", "content": "c" * 50}]
    assert [m["content"][0] for m in trim(msgs, 120)] == ["b", "c"]
    assert [m["content"][0] for m in trim(msgs, 10)] == ["c"]
    assert len(trim(msgs, 10)[0]["content"]) == 10
    assert trim(msgs, 1000) == msgs


def test_consult_history_and_thinking_stripped():
    def reply(messages, body):
        assert messages[0]["role"] == "system" and "physician" in messages[0]["content"]
        users = [m["content"] for m in messages if m["role"] == "user"]
        return f"<think>secret</think>Turn {len(users)}: you said {users[-1]}"

    with FakeLLM(reply) as m:
        p = Pipeline(settings(m.url))
        r1 = p.consult("c1", "hello")
        r2 = p.consult("c1", "again")
        r3 = p.consult("c2", "other")
    assert r1["answer"] == "Turn 1: you said hello" and r1["issues"] == [] and r1["tps"] == 30.0
    assert r2["answer"] == "Turn 2: you said again"
    assert r3["answer"] == "Turn 1: you said other"
    assert m.requests[1]["messages"][1:] == [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "Turn 1: you said hello"},
                                             {"role": "user", "content": "again"}]
    assert m.requests[0]["stream"] is True and m.requests[0]["max_tokens"] == 1500 and m.requests[0]["temperature"] == 0.7
    assert "secret" not in r1["answer"]


def test_truncated_is_an_issue_and_not_history():
    with FakeLLM(lambda m, b: ("half an answer", "length")) as m:
        p = Pipeline(settings(m.url))
        r = p.consult("c", "q")
        assert r["issues"] == ["truncated"] and r["answer"] == "half an answer"
        assert [x["role"] for x in p.conversations["c"].messages] == ["user"]


def test_ttl_and_forget():
    with FakeLLM(lambda m, b: "ok") as m:
        p = Pipeline(settings(m.url, ttl_sec=0))
        p.consult("c", "q")
        p.expire()
        assert "c" not in p.conversations
        p.consult("d", "q")
        assert p.forget("d") and not p.forget("d")


def test_http_round_trip_and_page():
    with FakeLLM(lambda m, b: "Take **500 mg** paracetamol.\n- every 6 h\n- max 4 g/day") as m:
        app = create_app(Pipeline(settings(m.url)))
        c = TestClient(app)
        assert c.get("/health").json()["model"] == "fake-model"
        page = c.get("/").text
        assert "<title>salve</title>" in page and "sessionStorage" in page and "http" not in page.split("<script>")[0].lower().replace("http-equiv", "")
        r = c.post("/consult", json={"conversation": "x", "text": "dose?"})
        assert r.status_code == 200 and r.json()["answer"].startswith("Take **500 mg**") and r.json()["model"] == "fake-model"
        assert c.post("/consult", json={"conversation": "", "text": "dose?"}).status_code == 400
        with c.stream("POST", "/consult", json={"conversation": "x", "text": "again", "stream": True}) as s:
            events = [json.loads(l[6:]) for l in s.iter_lines() if l.startswith("data: ")]
        assert "".join(e.get("delta", "") for e in events) == events[-1]["done"]["answer"]
        assert events[-1]["done"]["issues"] == []
        assert c.post("/forget", json={"conversation": "x"}).json()["forgotten"] is True


def test_token_required_when_configured():
    with FakeLLM(lambda m, b: "ok") as m:
        c = TestClient(create_app(Pipeline(settings(m.url)), token="s3cret"))
        assert c.get("/").status_code == 401
        assert c.get("/?token=s3cret").status_code == 200
        assert c.post("/consult", json={"conversation": "x", "text": "q"}, headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_model_down_is_reported():
    p = Pipeline(settings("http://127.0.0.1:9/v1", timeout_sec=2))
    c = TestClient(create_app(p))
    assert c.get("/health").status_code == 503
    assert c.post("/consult", json={"conversation": "x", "text": "q"}).status_code == 502
