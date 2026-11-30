import json
import sys
from argparse import Namespace
from pathlib import Path

import httpx

from fake_server import FakeLLM
from test_research import doctor, recorded

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import research_eval  # noqa: E402

ITEMS = [
    {"id": "rs-tx-01", "split": "heldout", "kind": "treatment", "question": "Is metformin lactic acidosis a worry?",
     "fact": "rare", "reference": {"source": "europepmc", "pmid": "31618624"}},
    {"id": "rs-tx-02", "split": "heldout", "kind": "treatment", "question": "What apixaban dose for my mother?",
     "fact": "2.5 mg", "reference": {"source": "openfda", "generic_name": "apixaban", "set_id": "x"}},
]


def doctor_and_judge(messages, body):
    system = messages[0]["content"] if messages[0]["role"] == "system" else ""
    if system.startswith("You check one answer"):
        return json.dumps({"verdict": "yes" if "rare" in messages[-1]["content"].split("Answer:")[1] else "no", "why": "w"})
    if system.startswith("You check whether one sentence"):
        return json.dumps({"verdict": "yes" if "rare" in messages[-1]["content"].lower() else "no", "why": "w"})
    return doctor(messages, body)


def setup(monkeypatch, tmp_path):
    monkeypatch.setattr(research_eval, "RESULTS", tmp_path)
    monkeypatch.setattr(research_eval, "load", lambda: ITEMS)
    real = research_eval.Research
    monkeypatch.setattr(research_eval, "Research", lambda *a, **kw: real(*a, web=recorded([]), **kw))


def args(**kw):
    base = dict(label="base", url=None, key_file=None, seeds=2, split="heldout", judge_url=None, judge_key_file=None,
                judge_model=None, workers=2, base=None, ids=None, gate=False)
    return Namespace(**{**base, **kw})


def test_run_score_report(monkeypatch, tmp_path, capsys):
    setup(monkeypatch, tmp_path)
    with FakeLLM(doctor_and_judge) as fake:
        assert research_eval.run(args(url=fake.url)) == 0
        trace = json.loads((tmp_path / "base" / "seed1" / "rs-tx-01.json").read_text())
        notes = [e["note"] for e in trace["events"] if "note" in e]
        assert trace["error"] is None and notes and all(n["text"] for n in notes)
        seeds = [b.get("seed") for b in fake.requests if b.get("response_format")]
        assert set(seeds) == {0, 1}
        assert research_eval.run(args(url=fake.url)) == 0
        assert "0 runs to do" in capsys.readouterr().out
        assert research_eval.score(args(judge_url=fake.url)) == 0
    scores = [json.loads(l) for l in (tmp_path / "base" / "scores.jsonl").read_text().splitlines()]
    assert len(scores) == 4
    by = {(s["id"], s["seed"]): s for s in scores}
    assert by[("rs-tx-01", 0)]["reference_found"] and not by[("rs-tx-02", 0)]["reference_found"]
    assert by[("rs-tx-01", 0)]["fact_right"] and by[("rs-tx-01", 0)]["quality"] == 1.0
    research_eval.report(args(base="base"))
    out = capsys.readouterr().out
    assert "| base | heldout | 0.500 (0.500, 0.500) | 1.000 (1.000, 1.000) | 1.000 (1.000, 1.000) | 2/2 |" in out
    assert "quality: base - base = +0.000 over 2 questions" in out


def test_cited_sentences_map_citations_to_source_texts():
    trace = {"events": [{"note": {"source": "a", "text": "A text"}}, {"note": {"source": "b", "text": "B text"}},
                        {"answer": {"text": "One [1]. Two [2][1]. Three.\n\nSources:\n[1] x", "sources": [{"id": "a"}, {"id": "b"}]}}]}
    assert research_eval.cited_sentences(trace) == [("One [1].", ["A text"]), ("Two [2][1].", ["B text", "A text"])]


def test_failed_run_is_run_again(monkeypatch, tmp_path, capsys):
    setup(monkeypatch, tmp_path)
    p = tmp_path / "base" / "seed0" / "rs-tx-01.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"id": "rs-tx-01", "seed": 0, "events": [], "seconds": 1, "error": "RuntimeError: 503"}))
    with FakeLLM(doctor_and_judge) as fake:
        research_eval.run(args(url=fake.url, seeds=1, ids="rs-tx-01"))
    assert "1 runs to do" in capsys.readouterr().out and json.loads(p.read_text())["error"] is None
