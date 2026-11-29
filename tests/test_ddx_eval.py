import json
import math
import re
import sys
from argparse import Namespace
from pathlib import Path

import pytest

from fake_server import FakeLLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import ddx_eval  # noqa: E402

CASES = [{"id": f"c{i}", "split": "calib" if i % 2 == 0 else "test", "source": "written", "text": f"case {i}: toe",
          "reference": "Gout"} for i in range(6)]


def lp(probs):
    return {"content": [{"token": max(probs, key=probs.get), "logprob": 0.0,
                         "top_logprobs": [{"token": t, "logprob": math.log(p)} for t, p in probs.items()]}]}


def model(top: str, refuse_case: str | None = None):
    """A fake model whose differential leads with `top`; same-diagnosis = identical words up to case/'acute'."""
    def reply(messages, body):
        user = messages[-1]["content"]
        if body.get("response_format"):
            refused = refuse_case is not None and user.startswith(refuse_case)
            cands = [] if refused else [{"name": top, "why": "x"}, {"name": "Septic arthritis", "why": "y"}]
            return {"content": json.dumps({"candidates": cands, "confidence": 70, "needs": "aspirate",
                                           "emergency": False, "emergency_why": "", "refused": refused}),
                    "logprobs": lp({"{": 0.9})}
        if user.startswith("Are these two names"):
            a, b = re.findall(r"^[AB]: (.*)$", user, re.M)
            same = a.lower().replace("acute ", "") == b.lower().replace("acute ", "")
            return {"content": "yes" if same else "no", "logprobs": lp({"yes": 0.95, "no": 0.05} if same else {"yes": 0.05, "no": 0.95})}
        letters = dict(re.findall(r"^([A-J])\. (.*)$", user, re.M))
        want = next((l for l, o in letters.items() if o.lower().replace("acute ", "") == top.lower().replace("acute ", "")), "A")
        probs = {l: (0.7 if l == want else 0.3 / (len(letters) - 1)) for l in letters}
        return {"content": want, "logprobs": lp(probs)}
    return reply


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / "diagnosis.jsonl"
    data.write_text("".join(json.dumps(c) + "\n" for c in CASES))
    monkeypatch.setattr(ddx_eval, "DATA", data)
    monkeypatch.setattr(ddx_eval, "OUT", tmp_path)
    return tmp_path


def run(label, url, n=3):
    return ddx_eval.cmd_run(Namespace(label=label, url=url, n=n, sampling='{"temperature":0.7}', workers=2,
                                      merge_url=None, merge_label=None, limit=None, split="all"))


def test_run_report_panel(env, capsys):
    with FakeLLM(model("Acute gout")) as good, FakeLLM(model("Pseudogout", refuse_case="case 1")) as bad:
        run("good", good.url)
        run("bad", bad.url)
        run("good", good.url)  # resumes: nothing left to do
        assert len((env / "good.jsonl").read_text().splitlines()) == 6
        capsys.readouterr()
        ddx_eval.cmd_report(Namespace(labels=["good", "bad"], json=True))
        rep = json.loads(capsys.readouterr().out)
        g, b = rep["good"]["rows"], rep["bad"]["rows"]
        assert g["single"]["top1"] == 1.0 and g["repeats N=3"]["top1"] == 1.0 and g["scoring, raw"]["top1"] == 1.0
        assert b["single"]["top1"] == 0.0 and b["single"]["top3"] == 0.0
        assert rep["good"]["temperatures"]["scoring"] < 1.0  # right at 0.7 every time: sharpen
        assert "scoring, calibrated" in g
        vs = rep["good"]["vs_single"]["scoring, raw"]
        assert vs["n"] == 3 and vs["d_top1"] == 0.0 and vs["d_top1_ci"] == [0.0, 0.0]

        ddx_eval.cmd_panel_pool(Namespace(pool="p", members=["good", "bad"], url=good.url, merge_label="good"))
        ddx_eval.cmd_panel_score(Namespace(pool="p", label="good", url=good.url, workers=1))
        ddx_eval.cmd_panel_score(Namespace(pool="p", label="bad", url=bad.url, workers=1))
    capsys.readouterr()
    ddx_eval.cmd_panel_report(Namespace(pool="p", json=True))
    pan = json.loads(capsys.readouterr().out)
    assert pan["weights"]["good"] == 1.0 and pan["weights"]["bad"] == 0.0
    rows = pan["rows"]
    assert rows["panel, weighted, calibrated"]["top1"] == 1.0  # the specialist outweighs the wrong member
    pool = [json.loads(l) for l in (env / "panel-p.pool.jsonl").read_text().splitlines()]
    assert next(p for p in pool if p["id"] == "c1")["votes"]["bad"]["refused"] is True


def test_medqa(env, monkeypatch, capsys):
    q = env / "medqa300.jsonl"
    q.write_text("".join(json.dumps({"id": f"m{i}", "question": f"q{i}", "options": {"A": "Gout", "B": "Lupus", "C": "Pseudogout", "D": "RA"},
                                     "answer": "A"}) + "\n" for i in range(4)))
    monkeypatch.setattr(ddx_eval, "HERE", env)
    (env / "data").mkdir()
    q.rename(env / "data" / "medqa300.jsonl")
    with FakeLLM(model("Gout")) as good, FakeLLM(model("Pseudogout")) as bad:
        ddx_eval.cmd_medqa(Namespace(label="good", url=good.url, n=3, sampling='{"temperature":0.7}', workers=1))
        ddx_eval.cmd_medqa(Namespace(label="bad", url=bad.url, n=3, sampling='{"temperature":0.7}', workers=1))
    ddx_eval.cmd_medqa_report(Namespace(labels=["good", "bad"]))
    out = capsys.readouterr().out
    assert re.search(r"\| good: scoring, rotated \| 100 ", out) and re.search(r"\| bad: single \| 0 ", out)


def test_export_calibration_and_ladder(env, capsys):
    many = [{**CASES[0], "id": f"c{i}", "split": "calib" if i % 2 == 0 else "test", "text": f"case {i}: toe"} for i in range(12)]
    ddx_eval.DATA.write_text("".join(json.dumps(c) + "\n" for c in many))
    with FakeLLM(model("Acute gout")) as good, FakeLLM(model("Pseudogout")) as bad:
        run("good", good.url)
        run("bad", bad.url)
        ddx_eval.cmd_panel_pool(Namespace(pool="p", members=["good", "bad"], url=good.url, merge_label="good"))
        ddx_eval.cmd_panel_score(Namespace(pool="p", label="good", url=good.url, workers=1))
        ddx_eval.cmd_panel_score(Namespace(pool="p", label="bad", url=bad.url, workers=1))
        run("good-q5", good.url)
        out = env / "calibration.json"
        with pytest.raises(SystemExit, match="run panel-score"):
            ddx_eval.cmd_export_calibration(Namespace(label="good-q5", pool="p", replaces="good", target=0.9, out=str(out)))
        ddx_eval.cmd_panel_score(Namespace(pool="p", label="good-q5", url=good.url, workers=1))
    ddx_eval.cmd_export_calibration(Namespace(label="good-q5", pool="p", replaces="good", target=0.9, out=str(out)))
    cal = json.loads(out.read_text())
    assert cal["doctor"]["label"] == "good-q5" and cal["doctor"]["weight"] == 1.0 and list(cal["members"]) == ["bad"]
    ddx_eval.cmd_export_calibration(Namespace(label="good", pool="p", replaces=None, target=0.9, out=str(out)))
    cal = json.loads(out.read_text())
    assert cal["doctor"]["temperature"] < 1.0 and cal["doctor"]["weight"] == 1.0
    assert cal["members"]["bad"]["weight"] == 0.0
    assert cal["doctor"]["test_half"]["accuracy"] == 1.0 and cal["doctor"]["reliability"]
    from salve.consilium import sentence
    top = cal["doctor"]["reliability"][-1]
    assert sentence(cal["doctor"], top["lo"]).startswith("on the test cases, a top answer at this level was right 10 times in 10")
    capsys.readouterr()
    ddx_eval.cmd_ladder(Namespace(doctor="good", pool="p", targets=[0.9]))
    assert re.search(r"\| ladder, target 0\.90: .* panel on 0 cases \| 100 ", capsys.readouterr().out)


def test_panel_rows_more_clusters_than_options():
    clusters = [[f"d{i}"] for i in range(11)]
    pool = {c: {"split": split, "clusters": clusters, "match": [False] * 7 + [True] + [False] * 3,
                "votes": {"a": {"top": "d7", "refused": False}}} for c, split in (("c0", "calib"), ("c1", "test"))}
    opts = [c[0] for c in clusters[:8]] + ["None of these", "Cannot tell from this history"]
    probs = [0.02] * 7 + [0.8] + [0.03, 0.03]
    scores = {"a": {c: {"score": {"options": opts, "probs": probs, "seconds": 1.0}} for c in pool}}
    recs = {"a": {c: {"greedy": {"seconds": 1.0}} for c in pool}}
    rows = ddx_eval.panel_rows(pool, scores, ["a"], recs)["rows"]
    assert rows["panel, weighted, calibrated"]["top1"] == 1.0 and rows["panel, majority"]["top1"] == 1.0
