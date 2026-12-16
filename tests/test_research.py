import json
import re
from pathlib import Path
from urllib.parse import unquote_plus

import httpx
from fastapi.testclient import TestClient

from fake_server import FakeLLM
from salve import research
from salve.pipeline import Pipeline, Settings
from salve.research import OWN_KNOWLEDGE, Research, crossref, full_text, label, merge, search
from salve.server import create_app

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data" / "research"
QUESTION = "My father has kidney disease and takes metformin. Is he at risk of lactic acidosis?"


def recorded(seen: list[str], full_text_times_out: bool = False, retracted: str | None = None,
             failing_query: str | None = None):
    """Europe PMC, openFDA (trimmed to the fields read) and Crossref answered from responses recorded on 2026-11-30."""
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        path = request.url.path
        if failing_query and failing_query in request.url.params.get("query", ""):
            return httpx.Response(500)
        if full_text_times_out and path.endswith("/fullTextXML"):
            raise httpx.ReadTimeout("timed out", request=request)
        if request.url.host == "www.ebi.ac.uk" and path.endswith("/search"):
            name = "review" if "PUB_TYPE" in request.url.params["query"] else ""
            d = json.loads((DATA / f"epmc_search_metformin{'_' + name if name else ''}.json").read_text())
            for r in d["resultList"]["result"]:
                if retracted and r.get("pmid") == retracted:
                    r["pubTypeList"]["pubType"].append("Retracted Publication")
            return httpx.Response(200, json=d)
        if request.url.host == "www.ebi.ac.uk" and path.endswith("/PMC13568782/fullTextXML"):
            return httpx.Response(200, content=(DATA / "epmc_fulltext_PMC13568782.xml").read_bytes())
        if request.url.host == "api.fda.gov" and path == "/drug/label.json":
            if '"apixaban"' in request.url.params["search"].lower():
                return httpx.Response(200, content=(DATA / "openfda_label_apixaban.json").read_bytes())
            return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "No matches found!"}})
        if request.url.host == "api.crossref.org" and path == "/works/10.1016/j.diabres.2019.107879":
            return httpx.Response(200, content=(DATA / "crossref_10.1016_j.diabres.2019.107879.json").read_bytes())
        return httpx.Response(404)
    return httpx.Client(transport=httpx.MockTransport(handler))


def doctor(messages, body):
    schema = (body.get("response_format") or {}).get("json_schema", {}).get("name")
    if schema == "queries":
        return json.dumps({"queries": [{"terms": "metformin lactic acidosis", "kind": "main"},
                                       {"terms": "metformin chronic kidney disease adverse effects", "kind": "harms"},
                                       {"terms": "metformin lactic acidosis", "kind": "review"},
                                       {"terms": "metformin lactic acidosis", "kind": "recent"}]})
    if schema == "picks":
        return json.dumps({"picks": [2]})
    if schema == "note":
        source = messages[-1]["content"]
        relevant = "Vildagliptin" not in source
        return json.dumps({"relevant": relevant, "fact": "Metformin-associated lactic acidosis is rare." if relevant else "",
                           "quotes": [], "study_type": "review", "n": None, "population": "adults with diabetes"})
    return "Lactic acidosis on metformin is rare [1]."


def test_research_code_calls_only_listed_hosts():
    allowed = set((ROOT / "salve" / "hosts.txt").read_text().split())
    named = set(re.findall(r"https?://([^/\"'\s]+)", (ROOT / "src" / "salve" / "research.py").read_text()))
    assert named and named <= allowed


def test_search_hits_from_recorded_response():
    hits = search(recorded([]), "metformin lactic acidosis PUB_TYPE")
    review = next(h for h in hits if h["pmcid"] == "PMC13568782")
    assert review["open_access"] and not review["preprint"] and not review["retracted"]
    assert review["year"] == 2026 and "Review" in review["types"] and review["abstract"]
    assert all("<" not in h["abstract"] for h in hits)


def test_full_text_is_body_paragraphs():
    text = full_text(recorded([]), "PMC13568782")
    assert text.startswith("Introduction\n") and "lactic acidosis" in text and len(text.splitlines()) > 20
    assert full_text(recorded([]), "PMC0") is None


def test_crossref_record():
    rec = crossref(recorded([]), "10.1016/j.diabres.2019.107879")
    assert rec == {"doi": "10.1016/j.diabres.2019.107879", "title": "Metformin lactic acidosis: Should we still be afraid?",
                   "year": 2019, "type": "journal-article", "retracted": False}
    assert crossref(recorded([]), "10.0/none") is None


def test_merge_round_robin_without_duplicates():
    web = recorded([])
    merged = merge([search(web, "a"), search(web, "a PUB_TYPE")])
    assert [h["id"] for h in merged] == ["PMC9226589", "31618624", "42730203", "43063382", "42178010"]
    assert len(merge([search(web, "a")] * 3, limit=2)) == 2


def test_run_keeps_only_keep_hits_for_the_reader():
    with FakeLLM(doctor) as fake:
        evs = list(Research(httpx.Client(), fake.url, recorded([]), keep=2).run(QUESTION))
    assert len(evs[1]["hits"]) == 2
    assert sum("note" in e or "skipped" in e for e in evs) == 2


def test_hop_adds_the_paper_the_model_picks_from_the_kept_papers_references():
    inner = recorded([])
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/MED/31618624/references"):
            return httpx.Response(200, json={"referenceList": {"reference": [
                {"source": "MED", "id": "900", "title": "Metformin in heart failure", "pubYear": "2010"},
                {"source": "MED", "id": "901", "title": "Lactic acidosis with metformin in kidney disease", "pubYear": "2014"}]}})
        if path.endswith("/references") or path.endswith("/citations"):
            return httpx.Response(200, json={"hitCount": 0})
        if "EXT_ID:901" in request.url.params.get("query", ""):
            return httpx.Response(200, json={"resultList": {"result": [
                {"pmid": "901", "title": "Lactic acidosis with metformin in kidney disease", "pubYear": "2014",
                 "abstractText": "Metformin-associated lactic acidosis was rare in kidney disease."}]}})
        return inner._transport.handle_request(request)
    with FakeLLM(doctor) as fake:
        evs = list(Research(httpx.Client(), fake.url, httpx.Client(transport=httpx.MockTransport(handler)), keep=2,
                            hop=True).run(QUESTION))
    hop = next(e["hop"] for e in evs if "hop" in e)
    assert hop["candidates"] == 2 and hop["picks"] == ["901"] and hop["added"] == ["901"] and hop["failed"] == []
    assert [h["id"] for h in next(e["hits"] for e in evs if "hits" in e)][-1] == "901"


def test_another_reader_model_writes_the_notes_and_the_doctor_the_rest():
    def names(log):
        return lambda m, b: log.append(((b.get("response_format") or {}).get("json_schema", {}).get("name"), b["model"])) or doctor(m, b)
    doc, other = [], []
    with FakeLLM(names(doc)) as fake, FakeLLM(names(other)) as rd:
        evs = list(Research(httpx.Client(), fake.url, recorded([]), keep=2,
                            reader=research.Member("ds", rd.url, model="ds")).run(QUESTION))
    assert other and other == [("note", "ds")] * sum("note" in e for e in evs)
    assert ("queries", "default") in doc and "note" not in [n for n, _ in doc]
    assert evs[-1]["answer"]["text"].startswith("Lactic acidosis on metformin is rare [1].")


def test_another_writer_model_writes_the_answer_and_the_doctor_the_rest():
    def names(log):
        return lambda m, b: log.append(((b.get("response_format") or {}).get("json_schema", {}).get("name"), b["model"])) or doctor(m, b)
    doc, other = [], []
    with FakeLLM(names(doc)) as fake, FakeLLM(names(other)) as wr:
        evs = list(Research(httpx.Client(), fake.url, recorded([]), keep=2,
                            writer=research.Member("ds", wr.url, model="ds")).run(QUESTION))
    assert other == [(None, "ds")]
    assert ("queries", "default") in doc and ("note", "default") in doc and None not in [n for n, _ in doc]
    assert evs[-1]["answer"]["text"].startswith("Lactic acidosis on metformin is rare [1].")


def test_draft_first_writer_revises_the_doctors_answer():
    draft = "Metformin rarely causes lactic acidosis."
    with FakeLLM(doctor) as fake:
        evs = list(Research(httpx.Client(), fake.url, recorded([]), draft=lambda q: draft).run(QUESTION))
        writer = [b for b in fake.requests if not b.get("response_format")]
    assert {"draft": draft} in evs
    assert len(writer) == 1 and writer[0]["messages"][0]["content"].startswith("You revise a doctor's draft")
    assert f"Draft:\n{draft}\n\nNotes:" in writer[0]["messages"][-1]["content"]
    assert evs[-1]["answer"]["text"].endswith("\n\n" + OWN_KNOWLEDGE)


def test_draft_is_the_answer_when_no_source_is_relevant():
    evs = list(Research(httpx.Client(), "http://unused", draft=lambda q: "D.").answer(QUESTION, [], 0.0))
    assert evs[-1]["answer"]["text"] == "D.\n\n" + OWN_KNOWLEDGE and evs[-1]["answer"]["sources"] == []


def test_run_plans_reads_and_cites_without_the_question_leaving(tmp_path):
    seen: list[str] = []
    with FakeLLM(doctor) as fake:
        evs = list(Research(httpx.Client(), fake.url, recorded(seen)).run(QUESTION))
    assert [next(iter(e)) for e in evs] == ["plan", "hits", "skipped"] + ["note"] * 4 + ["answer"]
    assert evs[2]["skipped"] == {"source": "PMC9226589", "read": "no text"}
    plan = evs[0]["plan"]
    assert [(q["kind"], q.get("sort")) for q in plan] == [
        ("main", None), ("main", "CITED desc"), ("harms", None), ("harms", "CITED desc"),
        ("review", None), ("review", "CITED desc"), ("recent", None)]
    assert "PUB_TYPE" in plan[4]["query"] and re.search(r"PUB_YEAR:\[\d{4} TO \d{4}\]", plan[6]["query"])
    assert plan[1]["query"] == "TITLE_ABS:(metformin lactic acidosis)"
    assert plan[5]["query"].startswith("(TITLE_ABS:(metformin lactic acidosis)) AND (PUB_TYPE:")
    assert sum("sort=CITED+desc" in u for u in seen) == 3
    reads = {e["note"]["source"]: e["note"]["read"] for e in evs if "note" in e}
    assert reads["42730203"] == "full text" and reads["31618624"] == "abstract"
    answer = evs[-1]["answer"]
    assert answer["text"].startswith("Lactic acidosis on metformin is rare [1].\n\nSources:\n[1] Metformin lactic acidosis")
    assert "PMID 31618624, doi:10.1016/j.diabres.2019.107879" in answer["text"]
    assert answer["sources"][0]["strength"] == "review"
    assert len(answer["sources"]) == 4
    assert list(answer["stages"]) == ["plan", "search", "read", "write"]
    assert seen and not any(w in u.lower() for u in seen for w in ("father", "takes"))


def test_full_text_timeout_reads_the_abstract_and_says_so():
    with FakeLLM(doctor) as fake:
        evs = list(Research(httpx.Client(), fake.url, recorded([], full_text_times_out=True)).run(QUESTION))
    reads = {e["note"]["source"]: e["note"]["read"] for e in evs if "note" in e}
    assert reads["42730203"] == "abstract; full text failed: ReadTimeout"
    assert {"source": "PMC9226589", "read": "no text; full text failed: ReadTimeout"} in [e.get("skipped") for e in evs]


def test_retracted_source_is_not_read():
    with FakeLLM(doctor) as fake:
        evs = list(Research(httpx.Client(), fake.url, recorded([], retracted="31618624")).run(QUESTION))
    assert {"source": "31618624", "read": "retracted"} in [e.get("skipped") for e in evs]
    assert "31618624" not in [e["note"]["source"] for e in evs if "note" in e]
    assert "31618624" not in [x["id"] for x in evs[-1]["answer"]["sources"]]


def test_research_endpoint_streams_events(tmp_path):
    with FakeLLM(doctor) as fake:
        pipe = Pipeline(Settings(model_url=fake.url, key_file=None, calibration_file=tmp_path / "none.json"))
        c = TestClient(create_app(pipe, research=Research(pipe.client, fake.url, recorded([]))))
        assert c.post("/research", json={"text": " "}).status_code == 400
        with c.stream("POST", "/research", json={"text": QUESTION}) as s:
            events = [json.loads(l[6:]) for l in s.iter_lines() if l.startswith("data: ")]
    assert events[0]["first"]["label"] == "From memory, not yet checked against the literature."
    assert events[1]["plan"] and events[-1]["answer"]["sources"]
    assert events[-1]["answer"]["lead"] == "**From the literature.**"
    assert not list(tmp_path.iterdir()) and not pipe.conversations


def test_research_waits_for_a_loading_model(tmp_path, monkeypatch):
    monkeypatch.setattr("salve.pipeline.LOAD_POLL_SEC", 0)
    with FakeLLM(doctor, wake=2) as fake:
        pipe = Pipeline(Settings(model_url=fake.url, key_file=None, calibration_file=tmp_path / "none.json"))
        evs = list(Research(pipe.client, fake.url, recorded([]), wait_loaded=pipe.wait_loaded).run(QUESTION))
    assert [next(iter(e)) for e in evs][:3] == ["loading", "loading", "plan"] and "answer" in evs[-1]


def test_label_is_the_dosage_section_of_the_newest_label():
    [h] = label(recorded([]), "Apixaban")
    assert h["source"] == "openfda" and h["id"] == "label:41a133ef-e461-48ad-8221-b735bdd0ec25" and h["year"] == 2026
    assert h["title"] == "ELIQUIS (Apixaban) label: dosage and administration"
    assert "2.5 mg twice daily in patients with at least two of the following characteristics" in h["abstract"]
    assert label(recorded([]), "nodrugatall") == []


def test_drugs_in_the_plan_bring_their_labels_into_the_answer():
    def with_drug(messages, body):
        if (body.get("response_format") or {}).get("json_schema", {}).get("name") == "queries":
            return json.dumps({"queries": [{"terms": "apixaban dose elderly", "kind": "main"},
                                           {"terms": "apixaban bleeding", "kind": "harms"},
                                           {"terms": "apixaban dosing", "kind": "review"}], "drugs": ["Apixaban", "apixaban "]})
        return doctor(messages, body)
    seen: list[str] = []
    with FakeLLM(with_drug) as fake:
        evs = list(Research(httpx.Client(), fake.url, recorded(seen)).run("Should my 82-year-old mother take less apixaban?"))
    assert evs[0]["plan"][0] == {"terms": "apixaban", "kind": "label", "query": "apixaban"} and len(evs[0]["plan"]) == 7
    note = next(e["note"] for e in evs if "note" in e and e["note"]["source"].startswith("label:"))
    assert note["read"] == "label"
    answer = evs[-1]["answer"]
    assert "ELIQUIS (apixaban) label: dosage and administration (2026). DailyMed setid 41a133ef" in answer["text"]
    assert answer["sources"][0]["source"] == "openfda" and answer["sources"][0]["set_id"].startswith("41a133ef")
    assert sum("api.fda.gov" in u for u in seen) == 1


def test_label_prefers_a_single_ingredient_product():
    d = json.loads((DATA / "openfda_label_apixaban.json").read_text())
    combo = json.loads(json.dumps(d["results"][0]))
    combo["set_id"], combo["openfda"]["generic_name"] = "combo", ["APIXABAN AND ASPIRIN"]
    d["results"].insert(0, combo)
    web = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=d)))
    assert label(web, "apixaban")[0]["set_id"] == "41a133ef-e461-48ad-8221-b735bdd0ec25"


def test_a_failed_search_is_reported_and_the_rest_still_answers(monkeypatch):
    monkeypatch.setattr(research, "RETRY_WAIT", 0)
    with FakeLLM(doctor) as fake:
        evs = list(Research(httpx.Client(), fake.url, recorded([], failing_query="PUB_YEAR")).run(QUESTION))
    failed = [e["search_failed"] for e in evs if "search_failed" in e]
    assert len(failed) == 1 and failed[0]["kind"] == "recent" and failed[0]["error"].startswith("HTTPStatusError")
    assert evs[-1]["answer"]["sources"]


def test_check_flags_numbers_preprints_and_unknown_citations():
    sources = [{"id": "a", "text": "Mortality fell by 28% (95% CI 20 to 35).", "preprint": False},
               {"id": "b", "text": "A preprint: 12 mg daily.", "preprint": True}]
    ok = "Mortality fell by 28% [1]. At 55 kg she needs a lower dose [1]. A preprint reports 12 mg daily [2]."
    assert research.check(ok, sources, {}, question="She weighs 55 kg.") == []
    lancet = [{"id": "c", "text": "21% per 1·0 mmol/L lower LDL", "preprint": False}]
    assert research.check("Events fell 21% per 1.0 mmol/L [1]. And per 1·0 mmol/L [1].", lancet, {}) == []
    assert [f["problem"] for f in research.check("Per 2·0 mmol/L [1].", lancet, {})] == ["2·0 mmol/L is not in the text of [1]"]
    bad = "Mortality fell by 40% [1]. One study used 12 mg [2]. Another found more [3]."
    assert [f["problem"] for f in research.check(bad, sources, {"a": "is retracted"})] == [
        "40% is not in the text of [1]", "[1] is retracted", "[2] is a preprint and the sentence does not say so",
        "[3] is not a source; the sources are [1] to [2]"]


def test_record_problems_against_the_doi_record():
    h = {"title": "Metformin and lactic acidosis in kidney disease", "year": 2019, "doi": "10.1/x"}
    rec = {"title": "Metformin and lactic acidosis in kidney disease.", "year": 2020, "type": "journal-article",
           "retracted": False}
    assert research.record_problem(h, rec) is None
    assert research.record_problem(h, {**rec, "retracted": True}) == "is retracted"
    assert research.record_problem(h, {**rec, "title": "Statins in the elderly"}).startswith("has a title that does not")
    assert research.record_problem(h, {**rec, "year": 2012}) == "has the year 2019, its DOI record 2012"


def gated_doctor(answers: list[str]):
    def answer(messages, body):
        if (body.get("response_format") or {}).get("json_schema"):
            return doctor(messages, body)
        return answers.pop(0) if len(answers) > 1 else answers[0]
    return answer


def test_gate_sends_failures_back_and_keeps_only_cited_sources():
    with FakeLLM(gated_doctor(["Lactic acidosis occurs in 45% of users [1]. It is rare [2].",
                               "Lactic acidosis on metformin is rare [1]."])) as fake:
        evs = list(Research(httpx.Client(), fake.url, recorded([]), gate=True).run(QUESTION))
    gates = [e["gate"] for e in evs if "gate" in e]
    assert [g["turn"] for g in gates] == [0, 1]
    assert gates[0]["failures"] == [{"sentence": "Lactic acidosis occurs in 45% of users [1].",
                                     "problem": "45% is not in the text of [1]"}]
    assert gates[1]["failures"] == []
    assert [g["text"] for g in gates] == ["Lactic acidosis occurs in 45% of users [1]. It is rare [2].",
                                          "Lactic acidosis on metformin is rare [1]."]
    answer = evs[-1]["answer"]
    assert answer["text"].startswith("Lactic acidosis on metformin is rare [1].\n\nSources:\n[1] Metformin lactic acidosis")
    assert [s["pmid"] for s in answer["sources"]] == ["31618624"]


def test_gate_strips_what_still_fails_after_two_fixes():
    with FakeLLM(gated_doctor(["Lactic acidosis occurs in 45% of users [1]."])) as fake:
        evs = list(Research(httpx.Client(), fake.url, recorded([]), gate=True).run(QUESTION))
    assert [e["gate"]["turn"] for e in evs if "gate" in e] == [0, 1, 2]
    answer = evs[-1]["answer"]
    assert answer["text"] == "Lactic acidosis occurs in 45% of users" + research.OWN + "."
    assert answer["sources"] == []


def test_rules_files_are_appended_to_their_role_only(tmp_path):
    (tmp_path / "writer.md").write_text("- Say how many people a trial had.\n")
    (tmp_path / "planner.md").write_text("")
    systems: dict[str, str] = {}
    def spy(messages, body):
        name = (body.get("response_format") or {}).get("json_schema", {}).get("name", "writer")
        systems[name] = messages[0]["content"]
        return doctor(messages, body)
    with FakeLLM(spy) as fake:
        list(Research(httpx.Client(), fake.url, recorded([]), rules=tmp_path).run(QUESTION))
    assert systems["writer"].endswith("\n\nRules:\n- Say how many people a trial had.")
    assert systems["queries"] == research.PLAN_PROMPT and systems["note"] == research.READ_PROMPT


def test_parse_review_keeps_only_flags_on_real_sentences():
    reply = "Sentence 2: 40% is 28% in note [1] -> say 28%\nsentence 9: no such sentence -> x\nOK otherwise"
    assert research.parse_review(reply, 3) == [{"n": 2, "problem": "40% is 28% in note [1] -> say 28%"}]
    assert research.parse_review("OK", 3) == []


def test_reviewer_flags_are_judged_by_the_writer_before_a_rewrite():
    def writer(messages, body):
        name = (body.get("response_format") or {}).get("json_schema", {}).get("name")
        if name == "flags":
            assert "Flags:\n1. " in messages[-1]["content"] and "\n2. " in messages[-1]["content"]
            return json.dumps({"flags": [{"n": 1, "valid": True}, {"n": 2, "valid": False}]})
        if name:
            return doctor(messages, body)
        if len(messages) > 2:
            assert '"It is common [1].": common contradicts note 1 -> say rare' in messages[-1]["content"]
            assert "Lactic acidosis is serious" not in messages[-1]["content"]
            return "It is rare [1]. Lactic acidosis is serious [1]."
        return "It is common [1]. Lactic acidosis is serious [1]."
    def reviewer(messages, body):
        assert body["model"] == "medgemma" and messages[0]["content"] == research.REVIEW_PROMPT
        assert "Answer:\n1. It is common [1].\n2. Lactic acidosis is serious [1]." in messages[-1]["content"]
        return "sentence 1: common contradicts note 1 -> say rare\nsentence 2: too strong -> soften"
    with FakeLLM(writer) as fake, FakeLLM(reviewer) as rev:
        member = research.Member(name="medgemma", url=rev.url, model="medgemma")
        evs = list(Research(httpx.Client(), fake.url, recorded([]), reviewer=member).run(QUESTION))
    review = next(e["review"] for e in evs if "review" in e)
    assert [f["n"] for f in review["flags"]] == [1, 2] and review["valid"] == [1]
    assert evs[-1]["answer"]["text"].startswith("It is rare [1]. Lactic acidosis is serious [1].")


def test_an_ok_review_costs_no_rewrite():
    calls: list[str] = []
    def writer(messages, body):
        calls.append((body.get("response_format") or {}).get("json_schema", {}).get("name") or "write")
        return doctor(messages, body)
    with FakeLLM(writer) as fake, FakeLLM(lambda m, b: "OK") as rev:
        evs = list(Research(httpx.Client(), fake.url, recorded([]), reviewer=research.Member("q", rev.url)).run(QUESTION))
    assert next(e["review"] for e in evs if "review" in e) == {"flags": [], "valid": []}
    assert calls.count("write") == 1 and "flags" not in calls


def test_get_tries_again_on_a_server_error_or_a_dropped_connection_but_not_on_a_client_error(monkeypatch, caplog):
    monkeypatch.setattr(research, "RETRY_WAIT", 0)
    answers = iter([503, "drop", 200])
    def handler(request):
        a = next(answers)
        if a == "drop":
            raise httpx.RemoteProtocolError("Server disconnected", request=request)
        return httpx.Response(a)
    assert research.get(httpx.Client(transport=httpx.MockTransport(handler)), "https://www.ebi.ac.uk/x").status_code == 200
    assert [r.getMessage() for r in caplog.records] == [
        "retry 1/2 www.ebi.ac.uk: HTTP 503", "retry 2/2 www.ebi.ac.uk: RemoteProtocolError"]
    calls = []
    web = httpx.Client(transport=httpx.MockTransport(lambda req: calls.append(1) or httpx.Response(404)))
    assert research.get(web, "https://www.ebi.ac.uk/x").status_code == 404 and len(calls) == 1
    web = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(503)))
    assert research.get(web, "https://www.ebi.ac.uk/x").status_code == 503


def test_writer_with_fallback_writes_when_up_and_the_doctor_writes_when_it_is_not(caplog):
    def names(log):
        return lambda m, b: log.append((b.get("response_format") or {}).get("json_schema", {}).get("name")) or doctor(m, b)
    for status, writes in (("loaded", "ds"), ("sleeping", None)):
        doc, other = [], []
        with FakeLLM(names(doc)) as fake, FakeLLM(names(other), status=status) as wr:
            evs = list(Research(httpx.Client(), fake.url, recorded([]), keep=2, fallback=True,
                                writer=research.Member("ds", wr.url)).run(QUESTION))
        assert evs[-1]["answer"]["writer"] == writes
        assert (other == [None]) is (writes == "ds") and (None in doc) is (writes is None)
        assert ("no writer loaded (ds at http" in caplog.text) is (writes is None)
        caplog.clear()


def test_writer_failing_mid_answer_falls_back_to_the_doctor():
    def broken(messages, body):
        raise RuntimeError("writer down")
    with FakeLLM(doctor) as fake, FakeLLM(broken) as wr:
        evs = list(Research(httpx.Client(), fake.url, recorded([]), keep=2, fallback=True,
                            writer=research.Member("ds", wr.url)).run(QUESTION))
    assert evs[-1]["answer"]["writer"] is None
    assert evs[-1]["answer"]["text"].startswith("Lactic acidosis on metformin is rare [1].")


def test_server_research_writer_setting_builds_a_writer_with_fallback(tmp_path, monkeypatch):
    built = {}
    monkeypatch.setattr("salve.server.Research", lambda *a, **kw: built.update(kw))
    s = Settings(model_url="http://x/v1", key_file=None, calibration_file=tmp_path / "none.json",
                 research_writer='{"name": "ds", "url": "http://ds/v1", "timeout": 900}')
    c = TestClient(create_app(Pipeline(s)))
    c.post("/research", json={"text": QUESTION})
    assert built["writer"] == [research.Member("ds", "http://ds/v1", timeout=900)] and built["fallback"] is True


def test_writers_in_order_first_loaded_writes_and_a_failing_one_hands_over_to_the_next():
    def broken(messages, body):
        raise RuntimeError("down")
    with FakeLLM(doctor) as fake, FakeLLM(doctor, status="sleeping") as asleep, FakeLLM(broken) as failing, \
         FakeLLM(doctor) as second:
        chain = [research.Member("kt", asleep.url), research.Member("gpu2", failing.url), research.Member("q2", second.url)]
        evs = list(Research(httpx.Client(), fake.url, recorded([]), keep=2, fallback=True, writer=chain).run(QUESTION))
    assert evs[-1]["answer"]["writer"] == "q2" and asleep.requests == []


def test_a_broad_question_is_split_and_each_sub_question_planned_and_read_on_its_own():
    subs = ["Does metformin cause lactic acidosis?", "Does kidney disease raise lactate?"]
    calls = []

    def broad(messages, body):
        schema = (body.get("response_format") or {}).get("json_schema", {}).get("name")
        calls.append((schema, messages[-1]["content"], messages[0]["content"]))
        if schema == "subquestions":
            return json.dumps({"subquestions": subs})
        return doctor(messages, body)

    with FakeLLM(broad) as fake:
        evs = list(Research(httpx.Client(), fake.url, recorded([]), hop=True, split=True)
                   .run("What raises the risk of lactic acidosis?"))
    assert next(e["split"] for e in evs if "split" in e) == subs
    assert [c[1] for c in calls if c[0] == "queries"] == subs
    assert not any("hop" in e for e in evs)
    hits = next(e["hits"] for e in evs if "hits" in e)
    assert len(hits) == len({h["id"] for h in hits}) and {h["sub"] for h in hits} <= set(subs)
    assert all(sum(h["sub"] == s for h in hits) <= research.SUB_KEEP for s in subs)
    reads = [c[1] for c in calls if c[0] == "note"]
    assert reads and all(r.startswith(f"Question: {s}\n") for r, s in zip(reads, [h["sub"] for h in hits]))
    write = next(c for c in calls if c[0] is None)
    assert write[2].startswith(research.LIST_WRITE_PROMPT) and f"Sub-question: {hits[0]['sub']}\n[1]" in write[1]


def test_a_narrow_question_is_not_split():
    def narrow(messages, body):
        if (body.get("response_format") or {}).get("json_schema", {}).get("name") == "subquestions":
            return json.dumps({"subquestions": []})
        return doctor(messages, body)

    with FakeLLM(narrow) as fake:
        evs = list(Research(httpx.Client(), fake.url, recorded([]), keep=2, split=True).run(QUESTION))
    assert not any("split" in e for e in evs)
    assert all("sub" not in h for h in next(e["hits"] for e in evs if "hits" in e))
    assert next(e["answer"] for e in evs if "answer" in e)["text"].startswith("Lactic acidosis on metformin is rare [1].")


def test_a_second_planning_round_sees_the_first_queries_and_kept_titles_and_adds_new_queries():
    asked = []
    def replanning(messages, body):
        if messages[0]["content"].startswith("You planned literature searches"):
            asked.append(messages[-1]["content"])
            return json.dumps({"queries": [{"terms": "metformin lactic acidosis", "kind": "main"},
                                           {"terms": "metformin renal impairment lactate", "kind": "main"}]})
        return doctor(messages, body)

    seen: list[str] = []
    with FakeLLM(replanning) as fake:
        evs = list(Research(httpx.Client(), fake.url, recorded(seen), keep=2, rounds=2).run(QUESTION))
    assert len(asked) == 1 and "- main: metformin lactic acidosis: " in asked[0] and "Kept for reading:\n- " in asked[0]
    more = next(e["replan"] for e in evs if "replan" in e)
    assert [q["terms"] for q in more] == ["metformin renal impairment lactate"] * 2
    assert sum("renal impairment lactate" in unquote_plus(u) for u in seen) == 2
    assert next(e["answer"] for e in evs if "answer" in e)["text"].startswith("Lactic acidosis on metformin is rare [1].")


def test_counters_pick_the_first_outcome_that_holds_and_logged_keeps_the_error_type_only(tmp_path):
    from salve.research import counters, logged
    base = [{"plan": [{"query": "a"}, {"query": "b"}]}, {"hits": [{"id": "x"}]},
            {"note": {"source": "x", "relevant": True, "fact": "RR 1.2"}}]
    answer = {"answer": {"text": "t", "sources": [{"id": "x"}], "seconds": 3.0}}
    assert counters(base + [answer])["outcome"] == "answered"
    assert counters(base + [{"gate": {"turn": 0, "failures": [{"sentence": "s"}]}}, answer])["outcome"] == "gate stripped"
    assert counters([{"plan": [{"query": "a"}]}, {"search_failed": {"query": "a"}}, {"hits": []},
                     {"answer": {"text": "t", "sources": []}}])["outcome"] == "search failed"
    assert counters(base)["outcome"] == "error"

    def failing():
        yield base[0]
        raise RuntimeError("the question: my mother's eGFR is 28")
    path = tmp_path / "failures" / "2026-12.jsonl"
    try:
        list(logged(failing(), path, "web"))
        raise AssertionError("no error")
    except RuntimeError:
        pass
    rec = json.loads(path.read_text())
    assert rec["error"] == "RuntimeError" and rec["outcome"] == "error" and "eGFR" not in path.read_text()


def test_source_line_names_study_strength():
    h = {"source": "europepmc", "title": "A trial", "year": 2020, "pmid": "1", "doi": "", "preprint": True,
         "retracted": False, "strength": research.strength({"study_type": "meta-analysis", "n": 12400})}
    assert research.source_line(1, h) == "[1] A trial (2020) (preprint). meta-analysis, 12,400 participants. PMID 1"
    assert research.strength({"study_type": "", "n": None}) == ""
    assert research.source_line(2, {**h, "strength": "", "preprint": False}) == "[2] A trial (2020). PMID 1"
