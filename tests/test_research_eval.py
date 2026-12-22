import itertools
import json
import shutil
import sys
from argparse import Namespace
from pathlib import Path

import httpx

from fake_server import FakeLLM
from test_research import doctor, recorded

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import research_eval  # noqa: E402
from salve import research as research_mod  # noqa: E402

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
    monkeypatch.setattr(research_eval, "WATCH", tmp_path / "watch.jsonl")
    monkeypatch.setattr(research_eval, "load", lambda: ITEMS)
    real = research_eval.Research
    monkeypatch.setattr(research_eval, "Research", lambda *a, **kw: real(*a, web=recorded([]), **kw))


def args(**kw):
    base = dict(label="base", url=None, key_file=None, seeds=2, split="heldout", judge_url=None, judge_key_file=None,
                judge_model=None, workers=2, base=None, ids=None, gate=False, no_research=False,
                rules=research_eval.RULES, role=None, source=None, reviewer_url=None, reviewer_model=None,
                reviewer_key_file=None, reader_url=None, reader_model=None, reader_key_file=None,
                writer_url=None, writer_model=None, writer_key_file=None,
                keep=research_eval.MAX_SOURCES, hop=False, subs=False, questions=None, draft=False,
                draft_from=None, fact_only=False, reasons=False, plan_prompt=None, search_only=False, reverse=False, labels=None, seed_offset=0, allow_diff=False, rounds=1, fact_prompt="base", tape=None, tape_mode="replay")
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
        assert not any("Numbers:" in json.dumps(b) for b in fake.requests)
        shutil.copytree(tmp_path / "base" / "seed0", tmp_path / "num" / "seed0")
        before = len(fake.requests)
        assert research_eval.score(args(judge_url=fake.url, label="num", fact_only=True, fact_prompt="numeric")) == 0
        assert len(fake.requests) - before == 2 and all("Numbers:" in json.dumps(b) for b in fake.requests[before:])
    num = [json.loads(l) for l in (tmp_path / "num" / "facts.jsonl").read_text().splitlines()]
    assert len(num) == 2 and all(r["judge"]["fact_prompt"] == "numeric" for r in num)
    scores = [json.loads(l) for l in (tmp_path / "base" / "scores.jsonl").read_text().splitlines()]
    assert len(scores) == 4
    by = {(s["id"], s["seed"]): s for s in scores}
    assert by[("rs-tx-01", 0)]["reference_found"] and not by[("rs-tx-02", 0)]["reference_found"]
    assert by[("rs-tx-01", 0)]["fact_right"] and by[("rs-tx-01", 0)]["quality"] == 1.0
    research_eval.report(args(base="base"))
    out = capsys.readouterr().out
    assert "| base | heldout | 0.500 (0.500, 0.500) | 1.000 (1.000, 1.000) | 1.000 (1.000, 1.000) | 2/2 |" in out
    assert "quality: base - base = +0.000 over 2 questions" in out
    assert "| base | 0 | 2 | 0 | 0 | 0/2 |" in out and "| base | 1 | 2 | 0 | 0 | 0/2 |" in out


def test_no_research_run_answers_without_search_and_scores_fact_only(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    monkeypatch.setattr(research_eval, "Research", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("searched")))
    with FakeLLM(doctor_and_judge) as fake:
        assert research_eval.run(args(url=fake.url, no_research=True)) == 0
        chats = [b for b in fake.requests if b.get("stream")]
        assert len(chats) == 4 and {b.get("seed") for b in chats} == {0, 1}
        assert all(b["messages"][-1]["content"] in {it["question"] for it in ITEMS} for b in chats)
        assert research_eval.score(args(judge_url=fake.url)) == 0
    scores = [json.loads(l) for l in (tmp_path / "base" / "scores.jsonl").read_text().splitlines()]
    assert len(scores) == 4 and all(s["fact_right"] and not s["reference_found"] for s in scores)

def test_cited_sentences_map_citations_to_source_texts():
    trace = {"events": [{"note": {"source": "a", "text": "A text"}}, {"note": {"source": "b", "text": "B text"}},
                        {"answer": {"text": "One [1]. Two [2][1]. Three.\n\nSources:\n[1] x", "sources": [{"id": "a"}, {"id": "b"}]}}]}
    assert research_eval.cited_sentences(trace) == [("One [1].", ["A text"]), ("Two [2][1].", ["B text", "A text"])]


def test_support_judge_gets_the_whole_source_text_and_the_hit_metadata():
    long = "x" * 7000 + " END OF TEXT"
    trace = {"events": [{"hits": [{"id": "a", "title": "Trial A", "year": "2021", "types": "['Journal Article']"}]},
                        {"note": {"source": "a", "text": long}},
                        {"answer": {"text": "One [1].\n\nSources:\n[1] x", "sources": [{"id": "a"}]}}]}
    sent = []
    class Chat:
        def complete(self, messages, **kw):
            sent.append(messages[1]["content"])
            return {"content": '{"verdict": "yes", "why": "w"}'}
    assert research_eval.judge_support(Chat(), trace) == [{"sentence": "One [1].", "supported": True, "why": "w"}]
    assert "END OF TEXT" in sent[0] and "Title: Trial A\nYear: 2021\nPublication types: ['Journal Article']" in sent[0]
    assert research_eval.cited_sentences(trace) == [("One [1].", [long])]


def test_judge_asks_again_with_more_tokens_when_its_reply_is_cut():
    sent = []
    class Chat:
        def complete(self, messages, **kw):
            sent.append(kw["max_tokens"])
            if kw["max_tokens"] == 300:
                return {"content": '{"verdict": "no", "why": "The answer states that', "finish_reason": "length"}
            return {"content": '{"verdict": "no", "why": "long"}', "finish_reason": "stop"}
    assert research_eval.judge(Chat(), "s", "u") == {"verdict": "no", "why": "long"}
    assert sent == [300, 1500]


def test_judge_asks_again_when_the_server_drops_the_connection(monkeypatch):
    monkeypatch.setattr(research_eval.time, "sleep", lambda s: None)
    calls = []
    class Chat:
        def complete(self, messages, **kw):
            calls.append(1)
            if len(calls) < 3:
                raise research_eval.httpx.RemoteProtocolError("Server disconnected without sending a response.")
            return {"content": '{"verdict": "yes", "why": "ok"}', "finish_reason": "stop"}
    assert research_eval.judge(Chat(), "s", "u")["verdict"] == "yes" and len(calls) == 3
    class Down:
        def complete(self, messages, **kw):
            raise research_eval.httpx.RemoteProtocolError("down")
    try:
        research_eval.judge(Down(), "s", "u")
        raise AssertionError("no error")
    except research_eval.httpx.RemoteProtocolError:
        pass


def test_judge_takes_the_leading_verdict_from_a_reply_broken_after_it():
    class Chat:
        def complete(self, messages, **kw):
            return {"content": '{"verdict": "no", "why": "it says "two" criteria"}', "finish_reason": "stop"}
    assert research_eval.judge(Chat(), "s", "u")["verdict"] == "no"
    class Bad:
        def complete(self, messages, **kw):
            return {"content": '{"why": "x" "verdict": "no"}', "finish_reason": "stop"}
    try:
        research_eval.judge(Bad(), "s", "u")
        raise AssertionError("no error")
    except ValueError:
        pass


def test_failed_run_is_run_again(monkeypatch, tmp_path, capsys):
    setup(monkeypatch, tmp_path)
    p = tmp_path / "base" / "seed0" / "rs-tx-01.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"id": "rs-tx-01", "seed": 0, "events": [], "seconds": 1, "error": "RuntimeError: 503"}))
    with FakeLLM(doctor_and_judge) as fake:
        research_eval.run(args(url=fake.url, seeds=1, ids="rs-tx-01"))
    assert "1 runs to do" in capsys.readouterr().out and json.loads(p.read_text())["error"] is None


def test_failures_per_role_on_dev_only(monkeypatch, tmp_path, capsys):
    dev = [{**it, "split": "dev"} for it in ITEMS] + [{**ITEMS[0], "id": "rs-tx-03", "split": "dev"},
                                                       {**ITEMS[0], "id": "rs-tx-04", "split": "heldout"}]
    monkeypatch.setattr(research_eval, "RESULTS", tmp_path)
    monkeypatch.setattr(research_eval, "load", lambda: dev)
    def trace(qid: str, events: list[dict]) -> None:
        p = tmp_path / "x" / "seed0" / f"{qid}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"id": qid, "seed": 0, "events": events, "seconds": 1, "error": None}))
    ref_hit = {"hits": [{"id": "31618624", "pmid": "31618624", "source": "europepmc", "title": "t"}]}
    fail = {"sentence": "It is 45% [1].", "problem": "45% is not in the text of [1]"}
    trace("rs-tx-01", [ref_hit, {"note": {"source": "31618624", "relevant": True, "fact": "rare"}},
                       {"gate": {"turn": 0, "failures": [fail]}}, {"gate": {"turn": 1, "failures": [fail]}},
                       {"gate": {"turn": 2, "failures": [fail]}}])
    trace("rs-tx-02", [{"plan": [{"terms": "apixaban dose", "kind": "main"}]}, {"hits": []}])
    trace("rs-tx-03", [ref_hit, {"note": {"source": "31618624", "relevant": False, "fact": ""}}])
    trace("rs-tx-04", [{"hits": []}])
    (tmp_path / "x" / "scores.jsonl").write_text(json.dumps(
        {"id": "rs-tx-01", "seed": 0, "fact_right": False, "fact_why": "says 45%", "cited": 2, "supported": 1}) + "\n")
    assert research_eval.failures(args(label="x")) == 0
    out = capsys.readouterr().out
    assert "x, dev: 3 traces, 2 not scored, reader notes not judged" in out
    assert "## planner: 1 on 1 questions\n- rs-tx-02 seed 0: queries apixaban dose" in out
    assert "## reader: 1 on 1 questions\n- rs-tx-03 seed 0: reference noted as not relevant" in out
    assert "## writer: 1 on 1 questions\n- rs-tx-01 seed 0: says 45%" in out
    assert "## writer unsupported: 1 on 1 questions\n- rs-tx-01 seed 0: 1 of 2 cited sentences" in out
    assert "## gate turn 0: 1 on 1 questions" in out and '## gate stripped: 1 on 1 questions\n- rs-tx-01 seed 0: 45% is not in the text of [1] in "It is 45% [1]."' in out
    assert "rs-tx-04" not in out


def test_replay_reruns_one_role_on_stored_traces(monkeypatch, tmp_path, capsys):
    setup(monkeypatch, tmp_path / "results")
    rules = tmp_path / "rules"
    rules.mkdir()
    (rules / "writer.md").write_text("- Name the study type.\n")
    with FakeLLM(doctor_and_judge) as fake:
        assert research_eval.run(args(url=fake.url, seeds=1, ids="rs-tx-01")) == 0
        before = len(fake.requests)
        assert research_eval.replay(args(url=fake.url, role="writer", source="base", label="w", rules=rules)) == 0
        writer_calls = fake.requests[before:]
        before = len(fake.requests)
        assert research_eval.replay(args(url=fake.url, role="reader", source="base", label="r")) == 0
        reader_calls = fake.requests[before:]
    assert len(writer_calls) == 1 and not writer_calls[0].get("response_format")
    assert writer_calls[0]["messages"][0]["content"].endswith("Rules:\n- Name the study type.")
    assert [b["response_format"]["json_schema"]["name"] for b in reader_calls[:-1]] == ["note"] * (len(reader_calls) - 1)
    base = json.loads((tmp_path / "results" / "base" / "seed0" / "rs-tx-01.json").read_text())
    w = json.loads((tmp_path / "results" / "w" / "seed0" / "rs-tx-01.json").read_text())
    assert w["replay_of"] == "base" and w["error"] is None
    assert [e for e in w["events"] if "note" in e] == [e for e in base["events"] if "note" in e]
    assert w["events"][-1]["answer"]["text"] == base["events"][-1]["answer"]["text"]


def test_second_sample_replay_offsets_the_seed_and_report_counts_discordant_runs(monkeypatch, tmp_path, capsys):
    setup(monkeypatch, tmp_path)
    with FakeLLM(doctor_and_judge) as fake:
        assert research_eval.run(args(url=fake.url, seeds=2)) == 0
        before = len(fake.requests)
        assert research_eval.replay(args(url=fake.url, role="writer", source="base", label="aa", ids="rs-tx-01",
                                         seed_offset=100)) == 0
        assert {b["seed"] for b in fake.requests[before:]} == {100, 101}
        assert research_eval.score(args(judge_url=fake.url, fact_only=True)) == 0
        assert research_eval.score(args(judge_url=fake.url, label="aa", fact_only=True)) == 0
        before = len(fake.requests)
        assert research_eval.run(args(url=fake.url, label="full-aa", ids="rs-tx-01", seed_offset=100)) == 0
        assert {b["seed"] for b in fake.requests[before:]} == {100, 101}
    full = json.loads((tmp_path / "full-aa" / "seed1" / "rs-tx-01.json").read_text())
    assert full["seed"] == 1 and full["sampling_seed"] == 101
    aa = json.loads((tmp_path / "aa" / "seed1" / "rs-tx-01.json").read_text())
    assert aa["seed"] == 1 and aa["sampling_seed"] == 101
    assert not (tmp_path / "aa" / "seed0" / "rs-tx-02.json").exists()
    facts = tmp_path / "aa" / "facts.jsonl"
    rows = [json.loads(l) for l in facts.read_text().splitlines()]
    facts.write_text("".join(json.dumps({**r, "fact_right": r["seed"] == 0}) + "\n" for r in rows))
    capsys.readouterr()
    assert research_eval.report(args(label="aa", base="base", fact_only=True)) == 0
    out = capsys.readouterr().out
    assert "paired by id and seed: 2, right only in aa 0, only in base 1 (discordant 1, sign test p 1.000)" in out
    assert "without the watch list" not in out
    (tmp_path / "watch.jsonl").write_text(json.dumps({"id": "rs-tx-02", "date": "2026-12-13", "why": "test"}) + "\n")
    assert research_eval.report(args(label="aa", base="base", fact_only=True)) == 0
    out = capsys.readouterr().out.split("without the watch list (1 questions):")
    assert len(out) == 2 and "(discordant 1," in out[1]
    assert research_eval.same(args(label="aa", base="base")) == 0
    assert "fact verdicts on identical answers: 2 judged in both, flipped 1" in capsys.readouterr().out


def test_traces_and_scores_record_their_servers_and_report_refuses_to_pair_different_records(monkeypatch, tmp_path, capsys):
    setup(monkeypatch, tmp_path)
    props = {"model_path": "/m/Reasoning-Medical-27B-Q5_K_M-imat.gguf", "build_info": "b12247-c1a4feb", "total_slots": 1,
             "default_generation_settings": {"params": {"top_k": 40}, "speculative": True}}
    with FakeLLM(doctor_and_judge, props=props) as fake:
        assert research_eval.run(args(url=fake.url, seeds=1)) == 0
        assert research_eval.replay(args(url=fake.url, role="writer", source="base", label="w")) == 0
        assert research_eval.score(args(judge_url=fake.url, fact_only=True)) == 0
        assert research_eval.score(args(judge_url=fake.url, label="w", fact_only=True)) == 0
    t = json.loads((tmp_path / "w" / "seed0" / "rs-tx-01.json").read_text())
    assert t["provenance"]["doctor"]["model_file"] == "Reasoning-Medical-27B-Q5_K_M-imat.gguf"
    assert t["provenance"]["doctor"]["slots"] == 1 and set(t["provenance"]["files"]) >= {"writer.md", "prompt.md"}
    row = json.loads((tmp_path / "w" / "facts.jsonl").read_text().splitlines()[0])
    assert row["judge"]["model"] == ["fake-model"] and row["judge"]["build"] == "b12247-c1a4feb"
    assert row["judge"]["speculative"] is True and "speculative" not in t["provenance"]["doctor"]
    capsys.readouterr()
    assert research_eval.report(args(label="w", base="base", fact_only=True)) == 0
    out = capsys.readouterr().out
    assert "judge of w: fake-model build b12247-c1a4feb speculative True (2 rows)" in out
    assert "within noise (under 0.03, or 1-2 items net)" in out
    for p in (tmp_path / "w" / "seed0").glob("*.json"):
        d = json.loads(p.read_text())
        d["provenance"]["doctor"]["slots"] = 4
        p.write_text(json.dumps(d))
    capsys.readouterr()
    assert research_eval.report(args(label="w", base="base", fact_only=True)) == 1
    assert "doctor.slots: w ['4'] vs base ['1']" in capsys.readouterr().err
    assert research_eval.report(args(label="w", base="base", fact_only=True, allow_diff=True)) == 0


def test_gate_fact_counts_answers_whose_rewrite_lost_the_fact(monkeypatch, tmp_path, capsys):
    setup(monkeypatch, tmp_path)
    (tmp_path / "g" / "seed0").mkdir(parents=True)
    for qid, first in (("rs-tx-01", "It is rare [1]."), ("rs-tx-02", "It is common [1].")):
        gates = [{"turn": 0, "failures": [{"sentence": "s", "problem": "p"}], "unchecked": [], "text": first},
                 {"turn": 1, "failures": [], "unchecked": [], "text": "It happens [1]."}]
        (tmp_path / "g" / "seed0" / f"{qid}.json").write_text(json.dumps(
            {"id": qid, "seed": 0, "error": None, "seconds": 1.0,
             "events": [{"gate": g} for g in gates] + [{"answer": {"text": "It happens [1]."}}]}))
    with FakeLLM(doctor_and_judge) as fake:
        assert research_eval.score(args(label="g", judge_url=fake.url, fact_only=True)) == 0
        assert research_eval.gate_fact(args(label="g", judge_url=fake.url)) == 0
    out = capsys.readouterr().out
    assert "rewritten answers judged before and after: 2; fact right before and after 0, lost by the rewrite 1, gained 0" in out
    assert "lost: rs-tx-01 seed 0" in out


def test_draft_first_run_and_writer_replay_with_drafts_from_a_no_research_label(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    with FakeLLM(doctor_and_judge) as fake:
        assert research_eval.run(args(url=fake.url, seeds=1, ids="rs-tx-01")) == 0
        assert research_eval.run(args(url=fake.url, seeds=1, ids="rs-tx-01", label="none", no_research=True)) == 0
        assert research_eval.run(args(url=fake.url, seeds=1, ids="rs-tx-01", label="live", draft=True)) == 0
        before = len(fake.requests)
        assert research_eval.replay(args(url=fake.url, role="writer", source="base", label="d", draft_from="none")) == 0
        writer_calls = fake.requests[before:]
    trace = lambda label: json.loads((tmp_path / label / "seed0" / "rs-tx-01.json").read_text())
    draft = trace("none")["events"][-1]["answer"]["text"]
    assert len(writer_calls) == 1 and f"Draft:\n{draft}\n\nNotes:" in writer_calls[0]["messages"][-1]["content"]
    assert {"draft": draft} in trace("d")["events"] and trace("d")["error"] is None
    assert any("draft" in e for e in trace("live")["events"]) and trace("live")["error"] is None


def test_fact_only_score_is_one_call_per_answer_and_the_full_score_reuses_it(monkeypatch, tmp_path, capsys):
    setup(monkeypatch, tmp_path)
    fact_calls = lambda reqs: sum(b["messages"][0]["content"].startswith("You check one answer") for b in reqs)
    with FakeLLM(doctor_and_judge) as fake:
        assert research_eval.run(args(url=fake.url)) == 0
        before = len(fake.requests)
        assert research_eval.score(args(judge_url=fake.url, fact_only=True)) == 0
        first = fake.requests[before:]
        assert research_eval.score(args(judge_url=fake.url, fact_only=True)) == 0
        assert len(fake.requests) == before + len(first)
        capsys.readouterr()
        assert research_eval.report(args(fact_only=True)) == 0
        assert "| base | heldout | 0.500 (0.500, 0.500) | 1.000 (1.000, 1.000) | 2/2 |" in capsys.readouterr().out
        before = len(fake.requests)
        assert research_eval.score(args(judge_url=fake.url)) == 0
        full = fake.requests[before:]
    assert len(first) == fact_calls(first) == 4 and fact_calls(full) == 0 and full
    facts = [json.loads(l) for l in (tmp_path / "base" / "facts.jsonl").read_text().splitlines()]
    scores = [json.loads(l) for l in (tmp_path / "base" / "scores.jsonl").read_text().splitlines()]
    assert len(facts) == 4 and "quality" not in facts[0]
    assert sorted((r["id"], r["seed"], r["fact_right"]) for r in scores) == sorted((r["id"], r["seed"], r["fact_right"]) for r in facts)


def test_a_trace_redone_after_an_error_is_scored_again(monkeypatch, tmp_path, capsys):
    setup(monkeypatch, tmp_path)
    with FakeLLM(doctor_and_judge) as fake:
        assert research_eval.run(args(url=fake.url)) == 0
        good = sorted((tmp_path / "base").glob("seed*/*.json"))[0]
        kept = good.read_text()
        failed = {**json.loads(kept), "error": "ReadTimeout: timed out", "events": []}
        good.write_text(json.dumps(failed))
        assert research_eval.score(args(judge_url=fake.url, fact_only=True)) == 0
        capsys.readouterr()
        assert research_eval.report(args(fact_only=True)) == 0
        assert "| 0.750 (0.500, 1.000) | 1/2 |" in capsys.readouterr().out
        good.write_text(kept)
        assert research_eval.score(args(judge_url=fake.url, fact_only=True)) == 0
        capsys.readouterr()
        assert research_eval.report(args(fact_only=True)) == 0
        assert "| 1.000 (1.000, 1.000) | 2/2 |" in capsys.readouterr().out


def test_reference_answers_cite_every_sentence_so_its_numbers_are_checked():
    fact = "Usually 200 mg on the first day. Then 100 mg a day"
    assert research_eval.cite_all(fact) == "Usually 200 mg on the first day [1]. Then 100 mg a day [1]"
    src = [{"id": "ref", "text": "Then 100 mg a day.", "preprint": False}]
    assert [f["problem"] for f in research_eval.check(research_eval.cite_all(fact), src, {})] == [
        "200 mg is not in the text of [1]"]


def test_review_replay_scores_flags_against_the_judge(monkeypatch, tmp_path, capsys):
    setup(monkeypatch, tmp_path)
    with FakeLLM(doctor_and_judge) as fake, FakeLLM(lambda m, b: "sentence 1: overstated -> soften") as rev:
        assert research_eval.run(args(url=fake.url, seeds=1, ids="rs-tx-01")) == 0
        capsys.readouterr()
        a = args(split="heldout", judge_url=fake.url, reviewer_url=rev.url, reviewer_model="medgemma")
        assert research_eval.replay_review(a) == 0
        assert research_eval.replay_review(a) == 0
        assert len(rev.requests) == 1
    out = capsys.readouterr().out
    assert "medgemma on base: 1 cited sentences, 0 without a judge verdict" in out
    assert "balanced accuracy" not in out
    flags = json.loads((tmp_path / "base" / "review-medgemma.jsonl").read_text().splitlines()[0])["flags"]
    assert flags == [{"n": 1, "problem": "overstated -> soften", "sentence": "Lactic acidosis on metformin is rare [1]."}]


def test_review_replay_scores_flags_against_hand_labels_and_skips_unlabelled_answers(monkeypatch, tmp_path, capsys):
    setup(monkeypatch, tmp_path)
    with FakeLLM(doctor_and_judge) as fake, FakeLLM(lambda m, b: "sentence 1: overstated -> soften") as rev:
        assert research_eval.run(args(url=fake.url, seeds=2, ids="rs-tx-01")) == 0
        sentence = "Lactic acidosis on metformin is rare [1]."
        (tmp_path / "base" / "hand.jsonl").write_text(json.dumps(
            {"id": "rs-tx-01", "seed": 0, "sentence": sentence, "label": "unsupported", "borderline": False}) + "\n")
        capsys.readouterr()
        assert research_eval.replay_review(args(reviewer_url=rev.url, reviewer_model="q", labels="hand")) == 0
        assert len(rev.requests) == 1
    out = capsys.readouterr().out
    assert "q on base: 1 cited sentences, 0 without a label in hand" in out
    assert [json.loads(x)["seed"] for x in (tmp_path / "base" / "review-q.jsonl").read_text().splitlines()] == [0]


def test_rerank_keeps_labels_first_then_the_paper_on_the_question_words():
    def paper(i, title, abstract):
        return {"id": i, "pmid": i, "doi": None, "title": title, "abstract": abstract, "open_access": False}
    off = [paper(str(n), f"Global burden of disease {n}", "Mortality across countries.") for n in range(10)]
    on = paper("99", "Metformin and lactic acidosis in kidney disease", "Lactic acidosis on metformin was rare.")
    label = {"id": "label:x", "pmid": None, "doi": None, "title": "apixaban label", "abstract": "a", "open_access": False}
    kept = research_eval.rerank("Is metformin lactic acidosis a worry with kidney disease?", ["metformin lactic acidosis"],
                                [label], [off, off[:3] + [on]])
    assert kept[0] is label and kept[1]["id"] == "99" and len(kept) == research_eval.MAX_SOURCES


def test_retrieval_variants_strip_year_ranges_and_review_words():
    assert research_eval.YEAR_RANGE_RE.sub(" ", "PSA screening 2019-2024").split() == ["PSA", "screening"]
    assert research_eval.REVIEW_WORDS_RE.sub(" ", "PSA screening systematic review meta-analysis").split() == ["PSA", "screening"]


def test_progress_line_shows_stages_notes_failed_queries_and_gate():
    events = [{"plan": []}, {"search_failed": {"query": "q", "kind": "main", "error": "x"}},
              {"note": {"relevant": True}}, {"note": {"relevant": False}},
              {"gate": {"turn": 0, "failures": [1]}}, {"gate": {"turn": 1, "failures": [1]}},
              {"answer": {"text": "", "stages": {"plan": 9.4, "search": 22.0, "read": 88.2}}}]
    assert research_eval.progress(events) == (
        " (plan 9 search 22 read 88; notes 1/2 relevant; 1 queries failed; gate 2 turns, stripped)")
    assert research_eval.progress([{"answer": {"text": "alone"}}]) == ""


def test_a_dropped_doctor_connection_waits_and_runs_the_question_again(monkeypatch):
    waits = []
    monkeypatch.setattr(research_eval, "doctor_back", lambda url: waits.append(url) or True)
    calls = []
    def flaky(events):
        calls.append(1)
        events.append({"note": len(calls)})
        if len(calls) == 1:
            raise httpx.ConnectError("Connection refused")
        events.append({"answer": {"text": "ok"}})
    events = [{"plan": []}]
    assert research_eval.attempt(flaky, events, "q seed 0", "http://x/v1") is None
    assert events == [{"plan": []}, {"note": 2}, {"answer": {"text": "ok"}}] and len(waits) == 1


def test_a_doctor_that_does_not_come_back_stops_the_run_and_other_errors_are_not_retried(monkeypatch):
    monkeypatch.setattr(research_eval, "doctor_back", lambda url: False)
    def dead(events):
        raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
    try:
        research_eval.attempt(dead, [], "q seed 0", "http://x/v1")
        raise AssertionError("expected SystemExit")
    except SystemExit as e:
        assert "a rerun resumes" in str(e)
    calls = []
    def bad(events):
        calls.append(1)
        raise RuntimeError("model server answered 500")
    assert research_eval.attempt(bad, [], "q seed 0", "http://x/v1") == "RuntimeError: model server answered 500"
    assert len(calls) == 1


def test_full_score_keeps_support_reasons_and_reasons_rejudges_only_answers_scored_without_them(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    support_calls = lambda reqs: sum(b["messages"][0]["content"].startswith("You check whether one sentence") for b in reqs)
    n = itertools.count()
    def judge(messages, body):
        if messages[0]["content"].startswith("You check whether one sentence"):
            return json.dumps({"verdict": "no" if next(n) % 2 else "yes", "why": "w"})
        return doctor_and_judge(messages, body)
    with FakeLLM(judge) as fake:
        assert research_eval.run(args(url=fake.url)) == 0
        assert research_eval.score(args(judge_url=fake.url)) == 0
        path = tmp_path / "base" / "scores.jsonl"
        scores = [json.loads(l) for l in path.read_text().splitlines()]
        assert all(len(r["support"]) == r["cited"] and sum(v["supported"] for v in r["support"]) == r["supported"]
                   and all(v["why"] for v in r["support"]) for r in scores)
        assert any(r["supported"] < r["cited"] for r in scores)
        before = len(fake.requests)
        assert research_eval.score(args(judge_url=fake.url, reasons=True)) == 0
        assert len(fake.requests) == before
        path.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "support"}) + "\n" for r in scores))
        assert research_eval.score(args(judge_url=fake.url, reasons=True)) == 0
        again = fake.requests[before:]
        assert research_eval.score(args(judge_url=fake.url, reasons=True)) == 0
        assert len(fake.requests) == before + len(again)
    partial = [r for r in scores if r["supported"] < r["cited"]]
    reasons = [json.loads(l) for l in (tmp_path / "base" / "reasons.jsonl").read_text().splitlines()]
    assert support_calls(again) == len(again) == sum(r["cited"] for r in partial)
    assert sorted((r["id"], r["seed"], r["scored_supported"], len(r["support"])) for r in reasons) == sorted(
        (r["id"], r["seed"], r["supported"], r["cited"]) for r in partial)
    assert all(v["why"] == "w" for r in reasons for v in r["support"])


def test_search_only_run_with_a_plan_prompt_file_stops_after_the_search(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    prompt = tmp_path / "plan_prompt.txt"
    prompt.write_text("CANDIDATE PLANNER PROMPT\n")
    with FakeLLM(doctor_and_judge) as fake:
        assert research_eval.run(args(url=fake.url, label="s", plan_prompt=prompt, search_only=True)) == 0
    systems = [b["messages"][0]["content"] for b in fake.requests]
    assert systems and all(s == "CANDIDATE PLANNER PROMPT" for s in systems)
    traces = [json.loads(p.read_text()) for p in sorted((tmp_path / "s").glob("seed*/*.json"))]
    assert len(traces) == 4 and all(t["error"] is None and "hits" in t["events"][-1] for t in traces)


def test_support_check_scores_each_judge_against_the_labels(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(research_eval, "RESULTS", tmp_path)
    trace = {"id": "rs-dx-01", "seed": 0, "events": [
        {"hits": [{"id": "a", "title": "T", "year": "2020", "types": ""}]},
        {"note": {"source": "a", "text": "Sensitivity was 90% in adults."}},
        {"answer": {"text": "Sensitivity 90% [1]. In children too [1].\n\nSources:\n[1] x", "sources": [{"id": "a"}]}}]}
    (tmp_path / "L" / "seed0").mkdir(parents=True)
    (tmp_path / "L" / "seed0" / "rs-dx-01.json").write_text(json.dumps(trace))
    labels = [{"id": "rs-dx-01", "seed": 0, "sentence": "Sensitivity 90% [1].", "label": "supported", "borderline": False},
              {"id": "rs-dx-01", "seed": 0, "sentence": "In children too [1].", "label": "unsupported", "borderline": False}]
    (tmp_path / "L" / "support_labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in labels))
    sent = []
    class Chat:
        def __init__(self, *a, **kw):
            pass
        def complete(self, messages, **kw):
            sent.append((messages[0]["content"], kw))
            quote = "sensitivity was 90%  in adults" if "Sensitivity 90%" in messages[1]["content"] else "in children"
            return {"content": json.dumps({"claims": [{"claim": "c", "quote": quote}], "verdict": "no", "why": "w"})}
    monkeypatch.setattr(research_eval, "Chat", Chat)
    args = Namespace(label="L", judge_url="u", judge_key_file=None, judge_model=None, workers=1, variants="quote,think")
    assert research_eval.support_check(args) == 0
    out = capsys.readouterr().out
    assert "| quote | 2/2 | 0 | 2 | 1 (50%) | 1 (50%) | 1/1 | 1 |" in out
    assert "Then decide" in sent[0][0] and sent[2][1]["chat_template_kwargs"] == {"thinking": True}
    assert len((tmp_path / "L" / "support_check-quote.jsonl").read_text().splitlines()) == 2
    research_eval.support_check(args)
    assert len(sent) == 4


def test_citation_hop_ranks_papers_linked_from_more_kept_papers_first_and_skips_kept_ones():
    kept = [{"pmid": "1"}, {"pmid": "2"}, {"pmid": None, "id": "PMC9"}]
    links_of = {"1": {"refs": ["2", "10", "11"], "cites": [["20", 500]]},
                "2": {"refs": ["10"], "cites": [["21", 900], ["11", 3]]}}
    assert research_mod.hop(kept, links_of) == ["11", "10", "21", "20"]  # 10 and 11 both twice; 11 is cited


def test_pick_asks_in_chunks_then_once_among_the_chunk_picks(monkeypatch):
    monkeypatch.setattr(research_mod, "PICK_CHUNK", 3)
    asked = []
    def call(client, url, messages, **params):
        lines = [l for l in messages[1]["content"].splitlines() if l[:1].isdigit()]
        asked.append(len(lines))
        return {"choices": [{"message": {"content": json.dumps({"picks": [len(lines), 1] if len(asked) < 3 else [3, 1]})}}]}
    monkeypatch.setattr(research_mod.ddx, "call", call)
    cands = [(str(n), f"title {n}", "2020") for n in range(1, 7)]
    assert research_mod.pick(None, "u", "q", cands, {}) == ["6", "3"]
    assert asked == [3, 3, 4]


def test_tape_records_the_search_then_replays_it_without_the_hosts(monkeypatch, tmp_path, capsys):
    setup(monkeypatch, tmp_path)
    monkeypatch.setattr(research_eval, "Research", research_mod.Research)
    seen = []
    real = research_eval.Tape
    monkeypatch.setattr(research_eval, "Tape", lambda folder, mode, split: real(folder, mode, split, inner=recorded(seen)._transport))
    with FakeLLM(doctor_and_judge) as fake:
        assert research_eval.run(args(url=fake.url, label="rec", tape="t", tape_mode="record")) == 0
        live = len(seen)
        assert live and len(set(seen)) == live
        assert research_eval.run(args(url=fake.url, label="rep", tape="t")) == 0
        assert len(seen) == live
        for f in (tmp_path / "rec").glob("seed*/*.json"):
            rec, rep = json.loads(f.read_text()), json.loads((tmp_path / "rep" / f.parent.name / f.name).read_text())
            assert rep["error"] is None and rep["provenance"]["tape"]["date"] == rec["provenance"]["tape"]["date"]
            assert [e for e in rep["events"] if "plan" in e or "hits" in e] == [e for e in rec["events"] if "plan" in e or "hits" in e]
        assert research_eval.same(args(label="rep", base="rec")) == 0
        out = capsys.readouterr().out
        assert "identical plan: 4/4" in out and "identical hits: 4/4" in out
        for f in (tmp_path / "tapes" / "t").glob("*.json"):
            if f.name != "tape.json" and "/search" in json.loads(f.read_text())["key"]:
                f.unlink()
        assert research_eval.run(args(url=fake.url, label="miss", tape="t", seeds=1)) == 0
    errors = [json.loads(f.read_text())["error"] for f in (tmp_path / "miss").glob("seed*/*.json")]
    assert errors and all(e and e.startswith("TapeMiss: GET https://www.ebi.ac.uk/") for e in errors)


def test_run_skips_runs_another_process_finished_and_reverse_starts_from_the_end(monkeypatch, tmp_path, capsys):
    setup(monkeypatch, tmp_path)
    done_by_other = []
    real_attempt = research_eval.attempt
    def attempt(one, events, what, url):
        if not done_by_other:
            other = research_eval.trace_path("base", 0, "rs-tx-01")
            other.parent.mkdir(parents=True, exist_ok=True)
            other.write_text(json.dumps({"id": "rs-tx-01", "seed": 0, "events": [], "error": None}))
            done_by_other.append(what)
        return real_attempt(one, events, what, url)
    monkeypatch.setattr(research_eval, "attempt", attempt)
    with FakeLLM(doctor_and_judge) as fake:
        assert research_eval.run(args(url=fake.url, reverse=True)) == 0
    out = capsys.readouterr().out
    assert done_by_other == ["rs-tx-02 seed 1"]
    assert "rs-tx-01 seed 0: done by another process" in out
    assert json.loads(research_eval.trace_path("base", 0, "rs-tx-01").read_text())["events"] == []
