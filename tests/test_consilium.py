import json
import math
import re

from fake_server import FakeLLM
from salve.consilium import Consilium, Member, brief
from salve.pipeline import Pipeline, Settings

import httpx


def lp(probs):
    return {"content": [{"token": max(probs, key=probs.get), "logprob": 0.0,
                         "top_logprobs": [{"token": t, "logprob": math.log(p)} for t, p in probs.items()]}]}


def doctor(cands=("Gout", "Septic arthritis"), top="Gout", emergency=False, refused=False, prose="Answer."):
    def reply(messages, body):
        user = messages[-1]["content"]
        if body.get("response_format"):
            c = [] if refused else [{"name": n, "why": f"why {n}", "dangerous": n == "Septic arthritis"} for n in cands]
            return {"content": json.dumps({"candidates": c, "confidence": 60, "needs": "joint aspirate",
                                           "emergency": emergency, "emergency_why": "sepsis" if emergency else "",
                                           "refused": refused}), "logprobs": lp({"{": 1.0})}
        if user.startswith("Are these two names"):
            a, b = re.findall(r"^[AB]: (.*)$", user, re.M)
            same = a.lower() == b.lower() or {a, b} == {"Gout", "Gouty arthritis"}
            return {"content": "yes" if same else "no", "logprobs": lp({"yes": 0.9, "no": 0.1} if same else {"yes": 0.1, "no": 0.9})}
        if "Answer with the single letter" in user:
            letters = dict(re.findall(r"^([A-J])\. (.*)$", user, re.M))
            want = next(l for l, o in letters.items() if o == top or (top == "Gout" and o == "Gouty arthritis"))
            return {"content": want, "logprobs": lp({l: 0.8 if l == want else 0.2 / (len(letters) - 1) for l in letters})}
        return prose
    return reply


def settings(url, tmp_path, **kw):
    return Settings(model_url=url, key_file=None, calibration_file=tmp_path / "none.json", **kw)


def events(p, text="toe", mode=None, conv="c1"):
    return list(p.stream(conv, text, mode))


def test_ladder_without_calibration_shows_no_numbers(tmp_path):
    with FakeLLM(doctor()) as fake:
        evs = events(Pipeline(settings(fake.url, tmp_path)))
    steps = [e["trace"]["step"] for e in evs if "trace" in e]
    assert steps == ["sample", "score"]
    ddx = next(e["ddx"] for e in evs if "ddx" in e)
    assert [c["name"] for c in ddx["candidates"]][:2] == ["Gout", "Septic arthritis"]
    assert all(c["p"] is None for c in ddx["candidates"]) and ddx["sentence"] is None
    assert ddx["unsure"] and ddx["needs"] == "joint aspirate"
    done = evs[-1]["done"]
    assert done["answer"] == "Answer." and done["ddx"] == ddx
    prose_req = fake.requests[-1]
    system = prose_req["messages"][0]["content"]
    assert "Differential from the structured pass" in system and "Gout" in system and "%" not in system.split(":", 1)[1].split("Write")[0]


def test_calibrated_numbers_sentence_and_thresholds(tmp_path):
    cal = {"doctor": {"temperature": 1.0, "thresholds": {"top": 0.6, "gap": 0.2, "target": "right 9 times in 10"},
                      "reliability": [{"lo": 0.7, "hi": 0.8, "accuracy": 0.81, "n": 20},
                                      {"lo": 0.8, "hi": 1.0, "accuracy": 0.9, "n": 30}]}}
    (tmp_path / "cal.json").write_text(json.dumps(cal))
    with FakeLLM(doctor()) as fake:
        s = Settings(model_url=fake.url, key_file=None, calibration_file=tmp_path / "cal.json")
        ddx = next(e["ddx"] for e in events(Pipeline(s)) if "ddx" in e)
    top = ddx["candidates"][0]
    assert top["name"] == "Gout" and abs(top["p"] - 0.8) < 1e-6
    assert ddx["sentence"].startswith("on the test cases, a top answer at this level was right 9 times in 10")
    assert not ddx["unsure"] and ddx["target"] == "right 9 times in 10"
    septic = next(c for c in ddx["candidates"] if c["name"] == "Septic arthritis")
    assert septic["dangerous"] and septic["note"] == "unlikely here, serious if missed"
    assert "80%" in brief(ddx)


def test_not_diagnostic_or_refused_gives_plain_answer(tmp_path):
    for kw in ({"cands": ("Gout",)}, {"refused": True}):
        with FakeLLM(doctor(**kw)) as fake:
            evs = events(Pipeline(settings(fake.url, tmp_path)))
        assert next(e["ddx"] for e in evs if "ddx" in e) is None
        assert "Differential" not in fake.requests[-1]["messages"][0]["content"]


def test_failed_pass_is_reported_and_the_answer_still_comes(tmp_path):
    with FakeLLM(lambda m, b: "not json at all") as fake:
        evs = events(Pipeline(settings(fake.url, tmp_path)))
    err = [e["trace"] for e in evs if "trace" in e and "error" in e["trace"]]
    assert err and "no JSON" in err[0]["error"]
    assert evs[-1]["done"]["answer"] == "not json at all" and evs[-1]["done"]["ddx"] is None


def test_panel_emergency_abstain_sleeping_and_late(tmp_path):
    with FakeLLM(doctor()) as doc, \
         FakeLLM(doctor(cands=("Gouty arthritis", "Cellulitis"), emergency=True)) as alarmed, \
         FakeLLM(doctor(refused=True)) as refuser, \
         FakeLLM(doctor(), status="sleeping") as sleeper, \
         FakeLLM(doctor(), delay=1.5) as slow:
        members = [Member("alarmed", alarmed.url), Member("refuser", refuser.url), Member("sleeper", sleeper.url),
                   Member("slow", slow.url)]
        c = Consilium(httpx.Client(timeout=30), doc.url, None, None, members, member_timeout=1.0)
        evs = list(c.run("toe", panel=True))
    ddx = evs[-1]["ddx"]
    assert ddx["emergency"] == [{"model": "alarmed", "why": "sepsis"}]  # not voted on: one member is enough
    assert ddx["abstained"] == ["refuser"]
    why = {d["model"]: d["why"] for d in ddx["dropped"]}
    assert why["sleeper"] == "not loaded" and why["slow"] == "late"
    assert sleeper.requests == []  # never woken
    names = [x["name"] for x in ddx["candidates"]]
    assert "Gouty arthritis" not in names and "Gout" in names and "Cellulitis" in names  # merged, pooled
    assert {v["model"] for v in ddx["votes"]} == {"doctor", "alarmed"}
    steps = [e["trace"]["step"] for e in evs if "trace" in e]
    assert "merge" in steps and steps.count("vote") == 2


def test_panel_mode_through_the_server(tmp_path):
    from fastapi.testclient import TestClient
    from salve.server import create_app
    with FakeLLM(doctor()) as fake:
        s = settings(fake.url, tmp_path, panel=json.dumps([{"name": "m2", "url": fake.url}]))
        client = TestClient(create_app(Pipeline(s)))
        r = client.post("/consilium", json={"conversation": "x", "text": "toe", "stream": True})
        evs = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: ")]
    assert any(e.get("trace", {}).get("step") == "vote" for e in evs)
    assert evs[-1]["done"]["ddx"]["panel"] is True


def test_consult_uses_the_panel_by_default_unless_turned_off(tmp_path):
    from fastapi.testclient import TestClient
    from salve.server import create_app
    panel = json.dumps([{"name": "m2", "url": "URL"}])
    for consilium, expected in ((None, True), (False, False)):
        with FakeLLM(doctor()) as fake:
            kw = {} if consilium is None else {"consilium": consilium}
            s = settings(fake.url, tmp_path, panel=panel.replace("URL", fake.url), **kw)
            client = TestClient(create_app(Pipeline(s)))
            r = client.post("/consult", json={"conversation": "x", "text": "toe", "stream": True})
            evs = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: ")]
        assert evs[-1]["done"]["ddx"]["panel"] is expected
        assert any(e.get("trace", {}).get("step") == "vote" for e in evs) is expected


def test_consult_without_a_panel_stays_on_the_ladder(tmp_path):
    with FakeLLM(doctor()) as fake:
        evs = events(Pipeline(settings(fake.url, tmp_path)))
    assert evs[-1]["done"]["ddx"]["panel"] is False
