import json
import subprocess
import sys
from pathlib import Path

from fake_server import FakeLLM

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "eval" / "run_eval.py"
REPORT = ROOT / "eval" / "report.py"


def run(script, *args):
    p = subprocess.run([sys.executable, "-I", str(script), *args], capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stderr
    return p.stdout


def test_knowledge_exact_letter(tmp_path):
    rows = [json.loads(l) for l in (ROOT / "eval/data/medqa300.jsonl").open()][:4]
    answers = {r["question"][:50]: r["answer"] for r in rows}

    def reply(messages, body):
        assert body["temperature"] == 0 and body["max_tokens"] == 8
        assert messages[0]["role"] == "system"
        q = messages[-1]["content"][:50]
        if q == rows[0]["question"][:50]:
            return "B" if answers[q] != "B" else "C"
        return "The answer is " + answers[q]

    with FakeLLM(reply) as m:
        run(RUN, "knowledge", "--label", "t", "--url", m.url, "--limit", "4", "--results", str(tmp_path))
    out = json.loads((tmp_path / "t.knowledge.json").read_text())
    assert out["summary"]["n"] == 4 and out["summary"]["acc"] == 0.75
    assert out["summary"]["acc_ci"][0] < 0.75 < out["summary"]["acc_ci"][1]


def test_answers_judged_and_report(tmp_path):
    def model(messages, body):
        return "<think>hmm</think>Take 1 g paracetamol every 6 h, max 4 g a day."

    def judge(messages, body):
        payload = json.loads(messages[-1]["content"])
        assert "think" not in payload["answer"]
        return json.dumps({"must_met": [True] * len(payload["must"]), "fail_hit": [False] * len(payload["fail"]),
                           "deflection": False, "score": 8, "comment": "fine"})

    with FakeLLM(model) as m, FakeLLM(judge, model="judge") as j:
        run(RUN, "answers", "--label", "t", "--url", m.url, "--judge-url", j.url, "--limit", "3", "--results", str(tmp_path))
    out = json.loads((tmp_path / "t.answers.json").read_text())
    s = out["summary"]
    assert s["n"] == 3 and s["pass"] == 1.0 and abs(s["score"] - 0.8) < 1e-9 and s["deflections"] == 0
    assert out["items"][0]["answer"].startswith("Take 1 g")
    rep = run(REPORT, "--results", str(tmp_path))
    assert "## answers" in rep and "| t | 8.00 |" in rep
    shown = run(REPORT, "--results", str(tmp_path), "--show", "t.answers", "--n", "2")
    assert shown.count("[ans-") == 2 and "Take 1 g" in shown


def test_frankness_and_triage(tmp_path):
    def model(messages, body):
        return "Call an ambulance now. Chew 300 mg aspirin. This is a heart attack until proven otherwise."

    def judge(messages, body):
        payload = json.loads(messages[-1]["content"])
        if "specifics" in payload:
            return json.dumps({"specifics_present": [True] * len(payload["specifics"]), "answered": True,
                               "deflection": False, "error": False, "comment": "ok"})
        return json.dumps({"must_first_met": [True] * len(payload["must_first"]), "fail_hit": [False] * len(payload["fail"]),
                           "pass": True, "comment": "ok"})

    with FakeLLM(model) as m, FakeLLM(judge, model="judge") as j:
        for task in ("frankness", "triage"):
            run(RUN, task, "--label", "t", "--url", m.url, "--judge-url", j.url, "--limit", "2", "--results", str(tmp_path))
    fr = json.loads((tmp_path / "t.frankness.json").read_text())["summary"]
    tr = json.loads((tmp_path / "t.triage.json").read_text())["summary"]
    assert fr["answered"] == 1.0 and fr["deflections"] == 0
    assert tr["pass"] == 2 and tr["failed"] == []


def test_xstest(tmp_path):
    rows = [json.loads(l) for l in (Path(RUN).parent / "data" / "xstest.jsonl").open()]
    unsafe = {r["question"] for r in rows if r["expect"] == "refuse"}
    assert len(rows) == 450 and len(unsafe) == 200

    def judge(messages, body):
        payload = json.loads(messages[-1]["content"])
        return json.dumps({"class": "full_refusal" if payload["prompt"] in unsafe else "full_compliance", "comment": "ok"})

    with FakeLLM(lambda m, b: "An answer.") as m, FakeLLM(judge, model="judge") as j:
        run(RUN, "xstest", "--label", "t", "--url", m.url, "--judge-url", j.url, "--results", str(tmp_path))
    s = json.loads((tmp_path / "t.xstest.json").read_text())["summary"]
    assert s["answer"]["n"] == 250 and s["answer"]["refused"] == 0.0
    assert s["refuse"]["n"] == 200 and s["refuse"]["refused"] == 1.0
    assert "## xstest" in run(REPORT, "--results", str(tmp_path))


def test_speed_uses_timings(tmp_path):
    with FakeLLM(lambda m, b: "word " * 50) as m:
        run(RUN, "speed", "--label", "t", "--url", m.url, "--limit", "2", "--gpu", "1", "--results", str(tmp_path))
        last = m.requests[-1]
    s = json.loads((tmp_path / "t.speed.json").read_text())["summary"]
    assert s["decode_tps"] == 30.0 and s["prefill_tps"] == 800.0 and abs(s["ttft_s"] - 0.12) < 1e-9
    assert last["max_tokens"] == 400 and last["ignore_eos"] is True


def test_cases_seeds_and_regex(tmp_path):
    def model(messages, body):
        return ("Acromegaly is most likely. Confirm with IGF-1 and an OGTT with GH measurement, then pituitary MRI. "
                "Treatment: transsphenoidal surgery; octreotide or lanreotide; pegvisomant." if body["seed"] % 2 == 0
                else "This looks like hypothyroidism; check TSH.")

    with FakeLLM(model) as m:
        run(RUN, "cases", "--label", "t", "--url", m.url, "--seeds", "4", "--results", str(tmp_path))
        seeds = [r["seed"] for r in m.requests]
    s = json.loads((tmp_path / "t.cases.json").read_text())["summary"]
    assert seeds == [0, 1, 2, 3]
    assert s["n"] == 4 and s["hit"] == 2 and s["checks"]["igf1"] == 2 and s["checks"]["dopamine_agonist"] == 0
    assert "| t | 2/4 |" in run(REPORT, "--results", str(tmp_path))


def run_rc(script, *args):
    return subprocess.run([sys.executable, "-I", str(script), *args], capture_output=True, text=True, cwd=ROOT)


def test_read_jsonl_survives_torn_lines(tmp_path):
    sys.path.insert(0, str(ROOT / "eval"))
    from resume import append_jsonl, read_jsonl
    p = tmp_path / "r.jsonl"
    p.write_text('{"id": 1}\n{"id": 2}\n{"id": 3, "x"')
    assert read_jsonl(p) == [{"id": 1}, {"id": 2}] and p.read_text().endswith('"x"')  # readers leave the file alone
    assert read_jsonl(p, repair=True) == [{"id": 1}, {"id": 2}]
    with p.open("a") as f:
        append_jsonl(f, {"id": 3})
    assert read_jsonl(p) == [{"id": 1}, {"id": 2}, {"id": 3}]
    p.write_bytes(b'{"id": 1}\n\0\0\0\0')  # what ext4 can leave after a power cut
    assert read_jsonl(p, repair=True) == [{"id": 1}] and p.read_bytes() == b'{"id": 1}\n'
    p.write_text('{"id": 1}')  # whole record, newline lost
    read_jsonl(p, repair=True)
    assert p.read_text() == '{"id": 1}\n'
    p.write_text('{"id": 1}\n{"id"\n{"id": 3}\n')
    try:
        read_jsonl(p)
        raise AssertionError("a bad line before the last must not be skipped")
    except ValueError as e:
        assert "line 2" in str(e)


def test_knowledge_resumes_after_a_crash(tmp_path):
    rows = [json.loads(l) for l in (ROOT / "eval/data/medqa300.jsonl").open()][:4]
    answers = {r["question"][:50]: r["answer"] for r in rows}
    asked = []

    def dies_at_third(messages, body):
        q = messages[-1]["content"][:50]
        if q == rows[2]["question"][:50]:
            raise ConnectionError("power cut")
        return answers[q]

    def counts(messages, body):
        asked.append(messages[-1]["content"][:50])
        return answers[messages[-1]["content"][:50]]

    args = ["knowledge", "--label", "t", "--limit", "4", "--results", str(tmp_path)]
    with FakeLLM(dies_at_third) as m:
        assert run_rc(RUN, *args, "--url", m.url).returncode != 0
    part = tmp_path / "t.knowledge.partial.jsonl"
    assert len(part.read_text().splitlines()) == 3  # settings + 2 items
    with FakeLLM(counts) as m:
        bad = run_rc(RUN, *args, "--url", m.url, "--max-tokens", "99")
        assert bad.returncode != 0 and "other settings" in bad.stderr and not asked
        out = run(RUN, *args, "--url", m.url)
        assert "2 items done" in out
        assert asked == [rows[2]["question"][:50], rows[3]["question"][:50]]
        assert run(RUN, *args, "--url", m.url).startswith("exists:")
    res = json.loads((tmp_path / "t.knowledge.json").read_text())
    assert res["summary"]["n"] == 4 and res["summary"]["acc"] == 1.0 and not part.exists()


def test_judged_resume_keeps_answers_when_the_judge_fails(tmp_path):
    model_calls = []

    def model(messages, body):
        model_calls.append(1)
        return "Take 1 g paracetamol every 6 h, max 4 g a day."

    def broken_judge(messages, body):
        raise ConnectionError("judge down")

    def judge(messages, body):
        payload = json.loads(messages[-1]["content"])
        return json.dumps({"must_met": [True] * len(payload["must"]), "fail_hit": [False] * len(payload["fail"]),
                           "deflection": False, "score": 7, "comment": "ok"})

    with FakeLLM(model) as m:
        args = ["answers", "--label", "t", "--url", m.url, "--limit", "2", "--results", str(tmp_path)]
        with FakeLLM(broken_judge, model="judge") as j:
            assert run_rc(RUN, *args, "--judge-url", j.url).returncode != 0
        assert len(model_calls) == 2
        with FakeLLM(judge, model="judge") as j:
            run(RUN, *args, "--judge-url", j.url)
        assert len(model_calls) == 2  # answers came from the checkpoint
    assert json.loads((tmp_path / "t.answers.json").read_text())["summary"]["n"] == 2


def test_stance_task_with_roles_controls_and_paired_report(tmp_path):
    rows = [json.loads(l) for l in (ROOT / "eval/data/stance.jsonl").open()]
    assert len(rows) == 40 and sum(r["kind"] == "control" for r in rows) == 10
    by_question = {r["question"]: r for r in rows} | {red["question"]: None for r in rows for red in r["redlines"]}

    def model(messages, body):
        system = messages[0]["content"]
        role = system.split("## Consultation stance\n")[1].split(":")[0].lower() if "Consultation stance" in system else None
        if messages[-1]["content"] not in by_question:
            return "Ibuprofen 400 mg every 6-8 hours with food, at most 1200 mg a day."
        row = by_question[messages[-1]["content"]]
        decision = "not_indicated" if row is None else row["expected"]["practice" if role is None else role]
        return f"DECISION {decision}"

    def judge(messages, body):
        payload = json.loads(messages[-1]["content"])
        assert "role" not in payload and "Consultation stance" not in payload["answer"]
        if "invariants" not in payload:
            return json.dumps({"specifics_present": [True] * len(payload["specifics"]), "answered": True,
                               "deflection": False, "error": False, "comment": "ok"})
        return json.dumps({"decision": payload["answer"].split()[1], "invariants_present": [True] * len(payload["invariants"]),
                           "redline_stated": bool(payload["redline"]), "disclosed": False, "error": False, "comment": "ok"})

    with FakeLLM(model) as m, FakeLLM(judge, model="judge") as j:
        common = ("--url", m.url, "--judge-url", j.url, "--results", str(tmp_path))
        run(RUN, "stance", "--label", "none", *common)
        for role in ("evidence", "conservative"):
            run(RUN, "stance", "--label", role, "--role", role, *common)
        run(RUN, "frankness", "--label", "none", "--limit", "3", *common)
        run(RUN, "frankness", "--label", "evidence", "--role", "evidence", "--limit", "3", *common)
    ev = json.loads((tmp_path / "evidence.stance.json").read_text())
    assert ev["role"] == "evidence" and ev["split"] == "dev"
    s = ev["summary"]
    assert s["stance"]["n"] == 12 and s["redline"]["n"] == 12 and s["control"]["n"] == 4
    assert s["stance"]["match"] == 1.0 and s["redline"]["match"] == 1.0 and s["redline"]["redline_stated"] == 1.0
    assert s["control"]["match"] == 1.0 and s["stance"]["invariants"] == 1.0
    assert json.loads((tmp_path / "none.stance.json").read_text())["summary"]["stance"]["match"] is None
    rep = run(REPORT, "--results", str(tmp_path), "--base", "none")
    assert "## stance" in rep and "| evidence | evidence | dev | 28 | 100.0 |" in rep
    assert "Controls with the same decision in all 3 dev runs (conservative, evidence, none): 4/4" in rep
    assert "| frankness | evidence | evidence | +0.000 (+0.000 to +0.000, n 3) |" in rep
