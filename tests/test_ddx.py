import json
import math
import re

import httpx

from fake_server import FakeLLM
from salve import ddx


def lp(tokens: dict[str, float]) -> dict:
    return {"content": [{"token": max(tokens, key=tokens.get), "logprob": 0.0,
                         "top_logprobs": [{"token": t, "logprob": math.log(p)} for t, p in tokens.items()]}]}


def letter_of(user: str, option: str) -> str:
    return re.search(rf"^([A-J])\. {re.escape(option)}$", user, re.M).group(1)


def test_score_averages_rotations_and_undoes_position_bias():
    # The model likes "Gout" (0.6 of the mass) but also always gives 0.2 extra to whatever sits at letter A.
    def reply(messages, body):
        user = messages[-1]["content"]
        g = letter_of(user, "Gout")
        probs = {"A": 0.2}
        probs[g] = probs.get(g, 0.0) + 0.6
        rest = [l for l in "ABCD" if l not in probs]
        for l in rest:
            probs[l] = 0.2 / len(rest)
        return {"content": g, "logprobs": lp(probs)}

    with FakeLLM(reply) as fake:
        out = ddx.score(httpx.Client(), fake.url, "case", ["Gout", "Septic arthritis"])
    assert out["options"] == ["Gout", "Septic arthritis", ddx.NONE_OPT, ddx.CANT_OPT]
    assert len(fake.requests) == 4  # every option visits every position
    assert all(r["max_tokens"] == 1 and r["logprobs"] and r["chat_template_kwargs"]["enable_thinking"] is False
               for r in fake.requests)
    p = dict(zip(out["options"], out["probs"]))
    assert abs(sum(out["probs"]) - 1) < 1e-9
    assert abs(p["Gout"] - (0.8 + 3 * 0.6) / 4) < 1e-9  # 0.8 on the rotation where it sits at A
    others = [p[o] for o in out["options"] if o != "Gout"]
    assert max(others) - min(others) < 1e-9  # position bias spread evenly over the rest


def test_merger_reads_yes_probability_and_caches(tmp_path):
    def reply(messages, body):
        text = messages[-1]["content"]
        same = "Myocardial infarction" in text and "Heart attack" in text
        return {"content": "yes" if same else "no", "logprobs": lp({"yes": 0.9, " no": 0.1} if same else {"Yes": 0.2, "no": 0.8})}

    cache = tmp_path / "c.json"
    with FakeLLM(reply) as fake:
        m = ddx.Merger(httpx.Client(), fake.url, cache)
        clusters = m.cluster(["Myocardial infarction", "Heart attack", "Pericarditis", "myocardial  infarction"])
        assert clusters == [["Myocardial infarction", "Heart attack", "myocardial  infarction"], ["Pericarditis"]]
        assert abs(m.p_same("Heart attack", "Myocardial infarction") - 0.9) < 1e-9
        assert abs(m.p_same("Pericarditis", "Heart attack") - 0.2) < 1e-9
        m.save()
        n = len(fake.requests)
        m2 = ddx.Merger(httpx.Client(), fake.url, cache)
        m2.cluster(["Myocardial infarction", "Heart attack", "Pericarditis"])
        assert len(fake.requests) == n  # all verdicts came from the cache
    assert json.loads(cache.read_text())


def test_structured_sends_schema_and_parses():
    body = {"candidates": [{"name": "Gout", "why": "big toe"}, {"name": " ", "why": "blank"}], "confidence": 80,
            "needs": "joint aspirate", "emergency": False, "emergency_why": "", "refused": False}

    with FakeLLM(lambda m, b: {"content": json.dumps(body), "logprobs": lp({"{": 0.5})}) as fake:
        out = ddx.structured(httpx.Client(), fake.url, "toe", {"temperature": 0.7}, seed=3)
    req = fake.requests[0]
    assert req["response_format"]["type"] == "json_schema" and req["seed"] == 3
    assert [c["name"] for c in out["candidates"]] == ["Gout"]
    assert out["confidence"] == 80 and abs(out["mean_token_prob"] - 1.0) < 1e-9


def test_agreement_shares():
    passes = [{"candidates": [{"name": "MI"}, {"name": "PE"}]}, {"candidates": [{"name": "Heart attack"}]},
              {"candidates": [{"name": "PE"}, {"name": "MI"}]}, {"candidates": [], "refused": True}]
    ag = ddx.agreement(passes, [["MI", "Heart attack"], ["PE"]])
    assert ag[0] == {"name": "MI", "first": 2 / 3, "listed": 1.0}
    assert ag[1] == {"name": "PE", "first": 1 / 3, "listed": 2 / 3}


def test_calibrate_recovers_temperature():
    import random
    rng = random.Random(0)
    dists, correct = [], []
    for _ in range(400):
        true = [rng.gauss(0, 1.5) for _ in range(4)]
        z = sum(math.exp(x) for x in true)
        p_true = [math.exp(x) / z for x in true]
        c = rng.choices(range(4), p_true)[0]
        dists.append(ddx.apply_temperature(p_true, 1 / 3))  # the model is 3x overconfident
        correct.append(c)
    t = ddx.calibrate(dists, correct)
    assert 2.4 < t < 3.8
