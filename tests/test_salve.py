import json
from pathlib import Path

import httpx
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
    assert m.requests[0]["stream"] is True and m.requests[0]["max_tokens"] == 2500 and m.requests[0]["temperature"] == 0.7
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
        assert "<title>salve</title>" in page and "/api/chat" in page and "http" not in page.split("<script>")[0].lower().replace("http-equiv", "")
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


def test_waits_while_the_model_loads_then_answers(monkeypatch):
    monkeypatch.setattr("salve.pipeline.LOAD_POLL_SEC", 0)
    with FakeLLM(lambda m, b: "ok", loading=3) as m:
        p = Pipeline(settings(m.url))
        evs = list(p.stream("c", "q"))
        assert [e["loading"]["seconds"] for e in evs if "loading" in e] == [0, 0, 0]
        assert evs[-1]["done"]["answer"] == "ok" and p.last_load_sec is not None
        m.loading = 1
        assert next(e for e in p.stream("c", "again") if "loading" in e)["loading"]["expected"] == 0


def test_asleep_model_wakes_on_the_request_and_the_ladder_still_runs(monkeypatch):
    from test_consilium import doctor
    monkeypatch.setattr("salve.pipeline.LOAD_POLL_SEC", 0)
    with FakeLLM(doctor(), wake=2) as m:
        evs = list(Pipeline(settings(m.url, ddx=True)).stream("c", "toe"))
    kinds = [next(iter(e)) for e in evs]
    assert kinds[:2] == ["loading", "loading"] and "ddx" in kinds and kinds[-1] == "done"
    assert next(e["ddx"] for e in evs if "ddx" in e) and not [e for e in evs if "trace" in e and "error" in e["trace"]]


def test_load_timeout_is_an_error(monkeypatch):
    monkeypatch.setattr("salve.pipeline.LOAD_POLL_SEC", 0)
    with FakeLLM(lambda m, b: "ok", loading=10**6) as m:
        with pytest.raises(RuntimeError, match="answered 503 after"):
            list(Pipeline(settings(m.url, load_timeout_sec=0.05)).stream("c", "q"))


def test_dropped_request_waits_for_the_restarted_server_and_goes_again(monkeypatch):
    monkeypatch.setattr("salve.pipeline.LOAD_POLL_SEC", 0)
    with FakeLLM(lambda m, b: "ok", drop=1) as m:
        with pytest.raises(httpx.RemoteProtocolError):
            Pipeline(settings(m.url)).consult("c", "q")
        m.drop = 1
        assert Pipeline(settings(m.url, wait_restart=True)).consult("c", "q")["answer"] == "ok"


def test_refused_connection_with_wait_restart_fails_after_the_load_timeout(monkeypatch):
    import socket
    monkeypatch.setattr("salve.pipeline.LOAD_POLL_SEC", 0)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{sock.getsockname()[1]}/v1"
    with pytest.raises(httpx.ConnectError):
        Pipeline(settings(dead, wait_restart=True, load_timeout_sec=0.05)).consult("c", "q")


def test_server_without_health_route_still_answers():
    with FakeLLM(lambda m, b: "ok", health=False) as m:
        assert Pipeline(settings(m.url)).consult("c", "q")["answer"] == "ok"


def test_page_and_usage_doc_carry_the_usage_examples():
    from salve.examples import EXAMPLES
    with FakeLLM(lambda m, b: "ok") as m:
        page = TestClient(create_app(Pipeline(settings(m.url)))).get("/").text
    assert "/*EXAMPLES*/" not in page and json.dumps(EXAMPLES[0]["text"]) in page
    readme = (Path(__file__).resolve().parents[1] / "docs" / "usage.md").read_text()
    for e in EXAMPLES:
        assert e["text"] in readme and e.get("then", "") in readme


def test_no_role_is_the_prompt_alone_and_a_role_adds_its_stance():
    with FakeLLM(lambda m, b: "ok") as m:
        p = Pipeline(settings(m.url))
        p.consult("a", "q")
        p.consult("b", "q", role="evidence")
    prompt = (ROOT / "salve" / "prompt.md").read_text().strip()
    assert m.requests[0]["messages"][0]["content"] == prompt
    stance = (ROOT / "salve" / "roles" / "evidence.md").read_text().strip()
    assert m.requests[1]["messages"][0]["content"] == prompt + "\n\n## Consultation stance\n" + stance
    with pytest.raises(ValueError, match="evidence, practice"):
        Pipeline(settings(m.url)).consult("c", "q", role="nope")


def test_role_reaches_the_prose_answer_only(tmp_path):
    from test_consilium import doctor
    with FakeLLM(doctor()) as m:
        p = Pipeline(settings(m.url, ddx=True))
        assert p.consult("c", "toe", role="conservative")["ddx"] is not None
    with_stance = [r for r in m.requests if any("Consultation stance" in x["content"] for x in r["messages"])]
    assert len(m.requests) > 1 and with_stance == [m.requests[-1]] and not m.requests[-1].get("response_format")


def test_consult_takes_a_role_and_refuses_an_unknown_one():
    with FakeLLM(lambda m, b: "ok") as m:
        c = TestClient(create_app(Pipeline(settings(m.url))))
        assert c.post("/consult", json={"conversation": "x", "text": "q", "role": "practice"}).status_code == 200
        r = c.post("/consilium", json={"conversation": "x", "text": "q", "role": "nope"})
    assert r.status_code == 400 and "conservative, evidence, practice" in r.json()["detail"]
    assert "Consultation stance\nPractice:" in m.requests[0]["messages"][0]["content"]
