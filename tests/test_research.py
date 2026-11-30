import json
import re
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from fake_server import FakeLLM
from salve import research
from salve.pipeline import Pipeline, Settings
from salve.research import Research, crossref, full_text, merge, search
from salve.server import create_app

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data" / "research"
QUESTION = "My father has kidney disease and takes metformin. Is he at risk of lactic acidosis?"


def recorded(seen: list[str], full_text_times_out: bool = False, retracted: str | None = None):
    """Europe PMC and Crossref answered from the responses recorded on 2026-11-30."""
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        path = request.url.path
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


def test_run_plans_reads_and_cites_without_the_question_leaving(tmp_path):
    seen: list[str] = []
    with FakeLLM(doctor) as fake:
        evs = list(Research(httpx.Client(), fake.url, recorded(seen)).run(QUESTION))
    assert [next(iter(e)) for e in evs] == ["plan", "hits", "skipped"] + ["note"] * 4 + ["answer"]
    assert evs[2]["skipped"] == {"source": "PMC9226589", "read": "no text"}
    plan = evs[0]["plan"]
    assert "PUB_TYPE" in plan[2]["query"] and re.search(r"PUB_YEAR:\[\d{4} TO \d{4}\]", plan[3]["query"])
    reads = {e["note"]["source"]: e["note"]["read"] for e in evs if "note" in e}
    assert reads["42730203"] == "full text" and reads["31618624"] == "abstract"
    answer = evs[-1]["answer"]
    assert answer["text"].startswith("Lactic acidosis on metformin is rare [1].\n\nSources:\n[1] Metformin lactic acidosis")
    assert "PMID 31618624, doi:10.1016/j.diabres.2019.107879" in answer["text"]
    assert len(answer["sources"]) == 4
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
    assert events[0]["plan"] and events[-1]["answer"]["sources"]
    assert not list(tmp_path.iterdir())


def test_research_waits_for_a_loading_model(tmp_path, monkeypatch):
    monkeypatch.setattr("salve.pipeline.LOAD_POLL_SEC", 0)
    with FakeLLM(doctor, wake=2) as fake:
        pipe = Pipeline(Settings(model_url=fake.url, key_file=None, calibration_file=tmp_path / "none.json"))
        evs = list(Research(pipe.client, fake.url, recorded([]), wait_loaded=pipe.wait_loaded).run(QUESTION))
    assert [next(iter(e)) for e in evs][:3] == ["loading", "loading", "plan"] and "answer" in evs[-1]
