"""Research answers: the doctor plans term queries, Europe PMC finds sources, the doctor notes each source, then
writes an answer from the notes only, each claim cited [n]. Only the search terms leave the machine; nothing is
written to disk. Hosts the code may call are in salve/hosts.txt.
"""
import html
import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Callable, Iterator

import httpx

from salve import ddx
from salve.consilium import Member, is_loaded
from salve.pipeline import THINK_RE, loading

log = logging.getLogger("salve")

RULES = Path(__file__).resolve().parents[2] / "salve" / "rules"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
CROSSREF = "https://api.crossref.org"
FDA = "https://api.fda.gov/drug/label.json"
PER_QUERY = 5
SEARCH_WORKERS = 4
TRIES = 3
RETRY_WAIT = 5.0
MAX_SOURCES = 8
SUB_KEEP = 3  # merged hits read per sub-question of a split question
HOP_REFS, HOP_CITES, HOP_ADD = 100, 25, 2
READ_CHARS = 12000
REVIEW_TYPES = ("Review", "Systematic Review", "Meta-Analysis", "Guideline", "Practice Guideline")
TAG_RE = re.compile(r"<[^>]+>")
CITE_RE = re.compile(r"\[(\d+)\]")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
NUMBER_RE = re.compile(r"(?<![\w.,·])(\d+(?:[.,·]\d+)?)\s*(%|percent\b|-?fold\b|mg/dL\b|mmol/L\b|mcg\b|µg\b|mg\b|kg\b|g\b|mL\b|ml\b)",
                       re.I)
OWN = " (the model's own knowledge, not from the sources found)"
GATE_TURNS = 2

PLAN_PROMPT = """You turn a medical question into literature search queries for Europe PMC.
Give 3 to 6 queries. Each query is a few search terms, never a sentence: generic drug names (never brand names
alone), the condition, the outcome. Kinds: "main" for the question itself, exactly one "harms" (adverse effects,
risks), exactly one "review" (a guideline, systematic review or meta-analysis is wanted), exactly one "recent"
(the same topic, limited by the service to the last 5 years). "drugs": the generic names of the drugs the
question asks about (at most 3; none when it names no drug); their US drug labels are read too. Reply with JSON only."""

PLAN_SCHEMA = {"type": "object", "properties": {"queries": {"type": "array", "minItems": 3, "maxItems": 6, "items": {
    "type": "object", "properties": {"terms": {"type": "string"},
                                     "kind": {"type": "string", "enum": ["main", "harms", "review", "recent"]}},
    "required": ["terms", "kind"]}},
    "drugs": {"type": "array", "maxItems": 3, "items": {"type": "string"}}}, "required": ["queries", "drugs"]}

REPLAN_PROMPT = """You planned literature searches for a medical question. Below are your queries, how many papers each
returned, and the titles of the papers kept for reading. Give 1 to 3 more queries for what the kept papers miss: the
trial, systematic review or guideline that would answer the question directly, or other terms for the same thing. Each
query is a few search terms, never a sentence, and none repeats an earlier one. Kinds as before: "main", "harms",
"review", "recent". Reply with JSON only."""

REPLAN_SCHEMA = {"type": "object", "properties": {"queries": {**PLAN_SCHEMA["properties"]["queries"], "minItems": 1,
                                                              "maxItems": 3}}, "required": ["queries"]}

SPLIT_PROMPT = """You decide whether a medical question needs one literature search or several.
It needs several when it asks for a list, a ranking or an overview of many factors, causes, treatments or ways (like
"what are the most effective ways to ...", "what affects ..."), so that no single paper answers it. A question about
one condition, one test, one treatment or a comparison of two or three named options needs one search: then
"subquestions" is empty. Otherwise give 4 to 8 subquestions, each about one factor and the question's outcome,
answerable by one literature search; include the factors the question gives as examples. Reply with JSON only."""

SPLIT_SCHEMA = {"type": "object", "properties": {"subquestions": {"type": "array", "maxItems": 8,
                                                                  "items": {"type": "string"}}},
                "required": ["subquestions"]}

READ_PROMPT = """You read one source for a medical question and write a note on what it says about the question.
"fact": what this source found that bears on the question, in one or two sentences, with its numbers.
"quotes": up to 3 sentences copied character for character from the source that carry the fact.
"study_type": e.g. randomized trial, cohort, case report, systematic review, guideline, animal study, cell study.
"n": the number of participants, or null. "population": who was studied.
"relevant": false when the source says nothing about the question (then the other fields may be empty).
Reply with JSON only."""

READ_SCHEMA = {"type": "object", "properties": {
    "relevant": {"type": "boolean"}, "fact": {"type": "string"},
    "quotes": {"type": "array", "maxItems": 3, "items": {"type": "string"}},
    "study_type": {"type": "string"}, "n": {"type": ["integer", "null"]}, "population": {"type": "string"}},
    "required": ["relevant", "fact", "quotes", "study_type", "n", "population"]}

WRITE_PROMPT = """You answer a medical question from numbered notes on sources, and from nothing else.
Every sentence that states a finding ends with the number of the note it comes from, like [2] or [1][3].
Name the study type and population when they limit the finding. If the notes do not answer the question, say so.
Do not list the sources; the service adds them."""

LIST_WRITE_PROMPT = """You answer a broad medical question from numbered notes on sources, and from nothing else.
The notes are grouped by sub-question, one factor each. Give a list of the factors, from the strongest evidence of an
effect to the weakest (study type, size, effect), each with its finding; every finding ends with the number of the
note it comes from, like [2] or [1][3]. Name the study type and population when they limit the finding. End with one
line naming the sub-questions the notes do not answer. Do not list the sources; the service adds them."""

DRAFT_WRITE_PROMPT = """You revise a doctor's draft answer to a medical question with numbered notes on sources.
Keep the draft's content and order. Where a note supports a sentence, end it with the note's number, like [2] or [1][3].
Where a note contradicts a sentence, correct it to what the note says and cite that note. Leave a sentence no note
speaks to as it is, without a number. Add a finding from the notes that answers the question and is missing, cited.
Name the study type and population when they limit a cited finding. Do not list the sources; the service adds them."""

OWN_KNOWLEDGE = "Sentences without a number are the model's own knowledge, not from these sources."


REVIEW_PROMPT = """You review an answer to a medical question. You get the question, the numbered notes the answer was
written from, and the answer with its sentences numbered. Check each sentence against the notes it cites: does the
note say it, with the same numbers and for the same population? Reply "OK" when every sentence holds. Otherwise reply
with at most 10 lines, one per problem, exactly in the form
sentence N: problem -> fix
and nothing else."""

FLAG_PROMPT = """A reviewer flagged sentences of your answer to a medical question. For each flag, decide from the notes
alone whether it is right: "valid": true when the notes show the sentence is wrong as the flag says, false when the
notes support the sentence as written. Reply with JSON only."""

FLAG_SCHEMA = {"type": "object", "properties": {"flags": {"type": "array", "items": {
    "type": "object", "properties": {"n": {"type": "integer"}, "valid": {"type": "boolean"}}, "required": ["n", "valid"]}}},
    "required": ["flags"]}

FLAG_RE = re.compile(r"^\s*sentence\s+(\d+)\s*:\s*(.+?)\s*$", re.I | re.M)
REVIEW_FLAGS = 10


def parse_review(reply: str, n_sentences: int) -> list[dict]:
    """The reviewer's flags as {"n", "problem"}: lines `sentence N: problem -> fix` with N a sentence of the answer,
    at most REVIEW_FLAGS; [] for OK or a reply without such lines."""
    flags = [{"n": int(m[1]), "problem": m[2]} for m in FLAG_RE.finditer(reply) if 0 < int(m[1]) <= n_sentences]
    return flags[:REVIEW_FLAGS]


def plain(text: str) -> str:
    return " ".join(html.unescape(TAG_RE.sub(" ", text or "")).split())


def hit(r: dict) -> dict:
    types = (r.get("pubTypeList") or {}).get("pubType") or []
    return {"id": r.get("pmid") or r.get("pmcid") or r.get("id"), "pmid": r.get("pmid"), "pmcid": r.get("pmcid"),
            "doi": r.get("doi"), "title": plain(r.get("title", "")), "year": int(r["pubYear"]) if r.get("pubYear") else None,
            "types": types, "preprint": r.get("source") == "PPR" or "Preprint" in types,
            "retracted": any(t.lower().startswith("retracted publication") for t in types),
            "open_access": r.get("isOpenAccess") == "Y" and bool(r.get("pmcid")),
            "abstract": plain(r.get("abstractText", "")), "source": "europepmc"}


def query_string(terms: str, kind: str, year: int) -> str:
    if kind == "review":
        types = " OR ".join(f'PUB_TYPE:"{t}"' for t in REVIEW_TYPES)
        return f"({terms}) AND ({types})"
    if kind == "recent":
        return f"({terms}) AND PUB_YEAR:[{year - 5} TO {year}]"
    return terms


def get(web: httpx.Client, url: str, params: dict | None = None) -> httpx.Response:
    """GET that waits and tries again on a 5xx or a failed connection (Europe PMC answers 503, times out or drops
    some requests of a burst, then answers the same URL a moment later); the last answer or error stands."""
    for attempt in range(TRIES - 1):
        try:
            r = web.get(url, params=params)
            if r.status_code < 500:
                return r
            reason = f"HTTP {r.status_code}"
        except httpx.TransportError as e:
            reason = type(e).__name__
        log.warning("retry %d/%d %s: %s", attempt + 1, TRIES - 1, httpx.URL(url).host, reason)
        time.sleep(RETRY_WAIT * (attempt + 1))
    return web.get(url, params=params)


def search(web: httpx.Client, query: str, size: int = PER_QUERY, sort: str | None = None) -> list[dict]:
    r = get(web, f"{EPMC}/search", {"query": query, "format": "json", "resultType": "core", "pageSize": size,
                                    **({"sort": sort} if sort else {})})
    r.raise_for_status()
    return [hit(x) for x in r.json().get("resultList", {}).get("result", [])]


def label(web: httpx.Client, generic: str) -> list[dict]:
    """The newest openFDA label of the drug with a dosage section, as a hit whose text is that section; a
    single-ingredient label before a combination; [] when openFDA has none."""
    name = re.sub(r"[^\w\s-]", "", generic).strip()
    if not name:
        return []
    r = get(web, FDA, {"search": f'openfda.generic_name:"{name}" AND _exists_:dosage_and_administration',
                       "limit": 10, "sort": "effective_time:desc"})
    if r.status_code == 404:  # openFDA's answer when nothing matches
        return []
    r.raise_for_status()
    results = r.json()["results"]

    def combination(x: dict) -> bool:
        return any(re.search(r",| and ", g, re.I) for g in x.get("openfda", {}).get("generic_name") or [])
    x = next((x for x in results if not combination(x)), results[0])
    brand = (x.get("openfda", {}).get("brand_name") or [name])[0]
    return [{"id": f"label:{x['set_id']}", "set_id": x["set_id"], "pmid": None, "pmcid": None, "doi": None,
             "title": f"{brand} ({name}) label: dosage and administration", "year": int(x["effective_time"][:4]) if x.get("effective_time") else None,
             "types": ["Drug label"], "preprint": False, "retracted": False, "open_access": False,
             "abstract": " ".join(x["dosage_and_administration"][0].split()), "source": "openfda"}]


def full_text(web: httpx.Client, pmcid: str) -> str | None:
    """Open-access body text from Europe PMC, one paragraph or heading per line; None when it has none."""
    r = web.get(f"{EPMC}/{pmcid}/fullTextXML")
    if r.status_code == 404:
        return None
    r.raise_for_status()
    body = ET.fromstring(r.content).find("body")
    if body is None:
        return None
    lines = [" ".join("".join(el.itertext()).split()) for el in body.iter() if el.tag in ("title", "p")]
    return "\n".join(x for x in lines if x) or None


def crossref(web: httpx.Client, doi: str) -> dict | None:
    """The DOI's record: title, year, type, retracted (a retraction notice points at it); None when unknown."""
    r = web.get(f"{CROSSREF}/works/{doi}")
    if r.status_code == 404:
        return None
    r.raise_for_status()
    m = r.json()["message"]
    parts = (m.get("issued") or {}).get("date-parts") or [[None]]
    updates = m.get("updated-by") or []
    return {"doi": m.get("DOI"), "title": plain((m.get("title") or [""])[0]), "year": parts[0][0],
            "type": m.get("type"), "retracted": any(u.get("type") == "retraction" for u in updates)}


def sentences(text: str) -> list[str]:
    return [x.strip() for x in SENTENCE_RE.split(text) if x.strip()]


def squash(text: str) -> str:
    return " ".join(text.split()).lower()


def number_in(value: str, text: str) -> bool:
    # The Lancet writes decimals with a middle dot (1·0 mmol/L).
    digits = re.split(r"[.,·]", value)
    for v in {sep.join(digits) for sep in ".,·"}:
        if re.search(rf"(?<![\d.,·]){re.escape(v)}(?![\d]|[.,·]\d)", text):
            return True
    return False


def words(title: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", title.lower()))


def record_problem(h: dict, rec: dict | None) -> str | None:
    """What is wrong with a cited paper against its DOI record; None when nothing is."""
    if rec["retracted"]:
        return "is retracted"
    a, b = words(h["title"]), words(rec["title"])
    if a and b and len(a & b) / len(a | b) < 0.5:
        return f"has a title that does not match its DOI record ({rec['title'][:120]})"
    if h["year"] and rec["year"] and abs(h["year"] - rec["year"]) > 1:
        return f"has the year {h['year']}, its DOI record {rec['year']}"
    return None


def check(text: str, sources: list[dict], problems: dict[str, str], question: str = "") -> list[dict]:
    """The gate's failures in an answer body: {"sentence", "problem"} per cited sentence whose [n] is not a source,
    whose number with a unit or % is in none of the cited sources' text (nor in the question, where the patient's own
    numbers come from), that cites a preprint without saying so, or that cites a source with a record problem
    (`problems`, by source id)."""
    out = []
    for sentence in sentences(text):
        nums = [int(n) for n in CITE_RE.findall(sentence)]
        if not nums:
            continue
        cited = [sources[n - 1] for n in nums if 0 < n <= len(sources)]
        for n in sorted({n for n in nums if not 0 < n <= len(sources)}):
            out.append({"sentence": sentence, "problem": f"[{n}] is not a source; the sources are [1] to [{len(sources)}]"})
        bare = CITE_RE.sub(" ", sentence)
        for value, unit in NUMBER_RE.findall(bare):
            if cited and not number_in(value, question) and not any(number_in(value, h.get("text", "")) for h in cited):
                out.append({"sentence": sentence, "problem": f"{value}{'' if unit == '%' else ' '}{unit} is not in the "
                            f"text of {''.join(f'[{n}]' for n in nums)}"})
        for n in sorted(set(nums)):
            if not 0 < n <= len(sources):
                continue
            h = sources[n - 1]
            if h.get("preprint") and "preprint" not in sentence.lower():
                out.append({"sentence": sentence, "problem": f"[{n}] is a preprint and the sentence does not say so"})
            if h["id"] in problems:
                out.append({"sentence": sentence, "problem": f"[{n}] {problems[h['id']]}"})
    return out


def strip_failed(text: str, failures: list[dict]) -> str:
    """Each failed sentence loses its citations and is marked as the model's own knowledge."""
    for sentence in dict.fromkeys(f["sentence"] for f in failures):
        bare = " ".join(CITE_RE.sub("", sentence).split())
        end = bare[-1] if bare and bare[-1] in ".!?" else ""
        text = text.replace(sentence, (bare[:-1] if end else bare).rstrip() + OWN + (end or "."), 1)
    return text


def keep_cited(text: str, sources: list[dict]) -> tuple[str, list[dict]]:
    """Only the sources the text cites, renumbered in their order."""
    used = sorted({int(n) for n in CITE_RE.findall(text) if 0 < int(n) <= len(sources)})
    new = {old: i for i, old in enumerate(used, 1)}
    return (CITE_RE.sub(lambda m: f"[{new[int(m[1])]}]" if int(m[1]) in new else m[0], text),
            [sources[n - 1] for n in used])


def expand(planned: list[dict]) -> list[dict]:
    year = date.today().year
    queries = []
    for q in [q for q in planned if q.get("terms", "").strip()]:
        terms = q["terms"].strip()
        queries.append({**q, "query": query_string(terms, q["kind"], year)})
        # Europe PMC's default ranking favours the newest papers; the most cited ones on the same terms in title
        # or abstract bring back the classic trials and reviews.
        if q["kind"] != "recent":
            queries.append({**q, "query": query_string(f"TITLE_ABS:({terms})", q["kind"], year), "sort": "CITED desc"})
    return queries


def merge(results: list[list[dict]], limit: int = MAX_SOURCES) -> list[dict]:
    """Round robin over the queries' ranked hits, the same paper once (by PMID, DOI or id), sources without any
    text left out, at most `limit`."""
    seen, out = set(), []
    for rank in range(max((len(r) for r in results), default=0)):
        for hits in results:
            if rank >= len(hits) or len(out) >= limit:
                continue
            h = hits[rank]
            keys = {k for k in (h["pmid"], (h["doi"] or "").lower() or None, h["id"]) if k}
            if keys & seen or not (h["abstract"] or h["open_access"]):
                continue
            seen |= keys
            out.append(h)
    return out


def links(web: httpx.Client, pmid: str) -> dict:
    """A paper's reference list (up to HOP_REFS) and its HOP_CITES most cited citing papers (of the first 100): PMIDs,
    and their titles and years."""
    def page(kind: str, size: int) -> list[dict]:
        r = get(web, f"{EPMC}/MED/{pmid}/{kind}", {"format": "json", "pageSize": size})
        r.raise_for_status()
        return (r.json().get(f"{kind[:-1]}List") or {}).get(kind[:-1]) or []
    refs = [x for x in page("references", HOP_REFS) if x.get("source") == "MED" and x.get("id")]
    cites = sorted((x for x in page("citations", 100) if x.get("source") == "MED" and x.get("id")),
                   key=lambda x: -int(x.get("citedByCount") or 0))[:HOP_CITES]
    return {"pmid": pmid, "refs": [x["id"] for x in refs], "cites": [[x["id"], int(x.get("citedByCount") or 0)] for x in cites],
            "titles": {x["id"]: [x.get("title") or "", x.get("pubYear") or ""] for x in refs + cites}}


def hop(kept: list[dict], links_of: dict[str, dict]) -> list[str]:
    """PMIDs linked to the kept papers (in their reference lists or citing them), not kept already, ranked by how
    many kept papers link to them, then by citation count."""
    have = {h["pmid"] for h in kept if h.get("pmid")}
    count: dict[str, int] = {}
    cited: dict[str, int] = {}
    for h in kept:
        ln = links_of.get(h.get("pmid"))
        if not ln:
            continue
        for p in dict.fromkeys([*ln["refs"], *(c for c, _ in ln["cites"])]):
            if p not in have:
                count[p] = count.get(p, 0) + 1
        cited.update({c: n for c, n in ln["cites"]})
    return sorted(count, key=lambda p: (-count[p], -cited.get(p, 0)))


PICK_CHUNK = 120
PICK_PROMPT = """You choose papers for a medical question. Below is the question, then numbered paper titles with
their year. Pick up to {n} papers whose results most likely answer the question directly: the trial, cohort or
accuracy study, or the review, on exactly the question's comparison and population. Reply with one JSON object:
{{"picks": [numbers]}}, best first; [] when none fits."""
PICK_SCHEMA = {"type": "object", "properties": {"picks": {"type": "array", "maxItems": HOP_ADD, "items": {"type": "integer"}}},
               "required": ["picks"]}


def pick(client: httpx.Client, url: str, question: str, cands: list[tuple[str, str, str]], seed: dict) -> list[str]:
    """The model's HOP_ADD picks (PMIDs) among candidates (pmid, title, year): chunks of PICK_CHUNK in their order,
    up to HOP_ADD picks each, then one pick among the chunk picks when there are more than HOP_ADD."""
    def ask(cs: list[tuple[str, str, str]]) -> list[str]:
        titles = "\n".join(f"{i}. {t} ({y})" for i, (_, t, y) in enumerate(cs, 1))
        d = ddx.call(client, url, [{"role": "system", "content": PICK_PROMPT.format(n=HOP_ADD)},
                                   {"role": "user", "content": f"Question: {question}\n\nPapers:\n{titles}"}],
                     max_tokens=200, temperature=0, **seed,
                     response_format={"type": "json_schema", "json_schema": {"name": "picks", "schema": PICK_SCHEMA}})
        raw = d["choices"][0]["message"].get("content") or ""
        nums = json.loads(raw)["picks"]
        bad = [n for n in nums if not 1 <= n <= len(cs)]
        if bad:
            raise ValueError(f"picks out of range 1-{len(cs)}: {bad}")
        return list(dict.fromkeys(cs[n - 1][0] for n in nums))[:HOP_ADD]
    picked = [p for i in range(0, len(cands), PICK_CHUNK) for p in ask(cands[i:i + PICK_CHUNK])]
    if len(picked) <= HOP_ADD:
        return picked
    by = {c[0]: c for c in cands}
    return ask([by[p] for p in picked])


def strength(note: dict) -> str:
    """The reader's study type and number of participants, as "meta-analysis, 12,400 participants"; "" when empty."""
    kind = (note.get("study_type") or "").strip().rstrip(".")
    n = note.get("n")
    return ", ".join(x for x in (kind, f"{n:,} participants" if isinstance(n, int) and n > 0 else "") if x)


def source_line(n: int, h: dict) -> str:
    if h["source"] == "openfda":
        return f"[{n}] {h['title']} ({h['year']}). DailyMed setid {h['set_id']}"
    ids = ", ".join(x for x in (f"PMID {h['pmid']}" if h["pmid"] else "", f"doi:{h['doi']}" if h["doi"] else "") if x)
    flags = "".join([" (preprint)" if h["preprint"] else "", " (retracted)" if h["retracted"] else ""])
    study = f" {h['strength']}." if h.get("strength") else ""
    return f"[{n}] {h['title']} ({h['year']}){flags}.{study} {ids}"


OUTCOMES = ("error", "search failed", "no hits", "nothing relevant", "gate stripped", "answered")


def counters(events: list[dict]) -> dict:
    """What one research run did, as counts only (no question, answer or source text), and its outcome: the first of
    OUTCOMES that holds. The app logs these per answer; the eval counts its traces the same way."""
    plans = [len(e.get("plan") or e.get("replan") or []) for e in events if "plan" in e or "replan" in e]
    hits = next((len(e["hits"]) for e in events if "hits" in e), 0)
    notes = [e["note"] for e in events if "note" in e]
    relevant = sum(1 for n in notes if n.get("relevant") and (n.get("fact") or "").strip())
    gates = [e["gate"] for e in events if "gate" in e]
    hop = next((e["hop"] for e in events if "hop" in e), None)
    answer = next((e["answer"] for e in events if "answer" in e), None)
    rec = {"split": next((len(e["split"]) for e in events if "split" in e), 0), "queries": sum(plans),
           "search_failed": sum(1 for e in events if "search_failed" in e), "hits": hits,
           "hop_failed": len(hop["failed"]) if hop else 0, "hop_added": len(hop["added"]) if hop else 0,
           "read": len(notes), "skipped": sum(1 for e in events if "skipped" in e), "relevant": relevant,
           "gate_turns": len(gates), "gate_stripped": len(gates[-1]["failures"]) if gates else 0,
           "sources": len(answer.get("sources") or []) if answer else 0, "seconds": answer.get("seconds") if answer else None}
    if answer is None:
        outcome = "error"
    elif rec["queries"] and rec["search_failed"] == rec["queries"]:
        outcome = "search failed"
    elif not hits:
        outcome = "no hits"
    elif not relevant:
        outcome = "nothing relevant"
    elif rec["gate_stripped"]:
        outcome = "gate stripped"
    else:
        outcome = "answered"
    return {**rec, "outcome": outcome}


def logged(events: Iterator[dict], path: Path, via: str) -> Iterator[dict]:
    """Passes a run's events through and appends its counters to `path` (one JSON line) when it ends, fails or is
    abandoned; an exception's type is kept, never its message (it can quote the question)."""
    seen, error = [], None
    try:
        for ev in events:
            seen.append(ev)
            yield ev
    except BaseException as e:
        error = type(e).__name__
        raise
    finally:
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M"), "via": via, **counters(seen)}
        if error:
            rec["error"] = error
        try:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError as e:
            log.warning("research: failure log not written: %s", type(e).__name__)


def failure_log(root: Path) -> Path:
    return root / "failures" / f"{time.strftime('%Y-%m')}.jsonl"


class Research:
    def __init__(self, client: httpx.Client, url: str, web: httpx.Client | None = None, max_tokens: int = 1500,
                 wait_loaded: Callable[[], Iterator[dict]] = lambda: iter(()), seed: int | None = None,
                 gate: bool = False, rules: Path = RULES, reviewer: Member | None = None, keep: int = MAX_SOURCES,
                 draft: Callable[[str], str] | None = None, plan_prompt: str = PLAN_PROMPT, hop: bool = False,
                 reader: Member | None = None, writer: Member | list[Member] | None = None, fallback: bool = False,
                 split: bool = False, rounds: int = 1):
        """`wait_loaded` is Pipeline.wait_loaded: {"loading"} events until the model server is up. `seed` goes with
        every model call (the eval's seeds). `gate`: check the answer (see `check`) and send failures back to the
        writer. `rules`: the folder of {planner,reader,writer,reviewer}.md, each appended to its role's prompt.
        `reviewer`: another model that checks the answer against the notes; the writer judges each of its flags
        before a rewrite. `keep`: how many merged hits go on to the reader. `draft`: the doctor's own answer to a question; with it the
        writer revises that answer with the notes instead of writing from the notes alone. `plan_prompt`: the planner's
        prompt (a candidate in a replay). `hop`: after the merge, up to HOP_ADD papers the kept ones cite or are cited
        by, picked by the model from their titles, also go to the reader. `reader`: another model that writes the notes
        (the doctor still plans, writes and checks). `writer`: another model that writes the answer, judges the
        reviewer's flags and rewrites; a list is an order of preference. `fallback`: each answer takes the first writer
        loaded at its start, the next loaded one when that fails while writing, and the doctor when none is left.
        `split`: a broad question (a list or ranking of many factors) goes out as 4-8 sub-questions, each planned,
        searched and read on its own (SUB_KEEP sources each, no hop), and the writer ranks the factors. `rounds=2`: a
        question that does not split gets a second planning round (see `replan`) before the merge."""
        self.split = split
        self.rounds = rounds
        self.hop = hop
        self.plan_prompt = plan_prompt
        self.keep = keep
        self.draft = draft
        self.drafted: str | None = None
        self.reviewer = reviewer
        self.reviewer_client = reviewer.client() if reviewer else None
        self.reader = reader
        self.reader_client = reader.client() if reader else None
        self.writers = writer if isinstance(writer, list) else [writer] if writer else []
        self.writer = self.writers[0] if self.writers else None
        self.writer_clients = {id(m): m.client() for m in self.writers}
        self.fallback = fallback
        self.gate = gate
        self.rules_dir = rules
        self.client = client
        self.seed = {"seed": seed} if seed is not None else {}
        self.wait_loaded = wait_loaded
        self.url = url
        self.web = web or httpx.Client(timeout=httpx.Timeout(60, connect=10), headers={"User-Agent": "salve/0.1"})
        self.max_tokens = max_tokens

    def rules(self, role: str) -> str:
        """The role's rules file, read on each call so a replay can point at another folder; "" while it is empty."""
        path = self.rules_dir / f"{role}.md"
        text = path.read_text().strip() if path.exists() else ""
        return f"\n\nRules:\n{text}" if text else ""

    def first_loaded(self, writers: list[Member]) -> Member | None:
        return next((m for m in writers if is_loaded(self.writer_clients[id(m)], m)), None)

    def via(self, member: Member | None) -> tuple[httpx.Client, str]:
        if member is None:
            return self.client, self.url
        return (self.writer_clients[id(member)] if member is self.writer else self.reader_client), member.url

    def _json(self, system: str, user: str, name: str, schema: dict, max_tokens: int, member: Member | None = None) -> dict:
        client, url = self.via(member)
        d = ddx.call(client, url, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                     max_tokens=max_tokens, temperature=0, **self.seed, **({"model": member.model} if member and member.model else {}),
                     response_format={"type": "json_schema", "json_schema": {"name": name, "schema": schema}})
        choice = d["choices"][0]
        raw = choice["message"].get("content") or ""
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"{name} returned no JSON ({choice.get('finish_reason')}): {raw[:200]!r}") from e

    def plan(self, question: str) -> list[dict]:
        out = self._json(self.plan_prompt + self.rules("planner"), question, "queries", PLAN_SCHEMA, 400)
        drugs = list(dict.fromkeys(d.strip().lower() for d in out.get("drugs", []) if d.strip()))[:3]
        return [{"terms": d, "kind": "label", "query": d} for d in drugs] + expand(out.get("queries", [])[:6])

    def replan(self, question: str, queries: list[dict], fetched: list[list[dict]], kept: list[dict]) -> list[dict]:
        """The second planning round: up to 3 more queries, from the first ones, their hit counts and the kept titles."""
        lines = [f'- {q["kind"]}: {q["terms"]}' + (" (most cited)" if q.get("sort") else "") + f": {len(h)} papers"
                 for q, h in zip(queries, fetched)]
        user = (f"Question: {question}\n\nQueries:\n" + "\n".join(lines) + "\n\nKept for reading:\n"
                + ("\n".join(f"- {h['title']}" for h in kept) or "(none)"))
        out = self._json(REPLAN_PROMPT + self.rules("planner"), user, "queries", REPLAN_SCHEMA, 300)
        before = {q["query"] for q in queries}
        return [q for q in expand(out.get("queries", [])[:3]) if q["query"] not in before]

    def subquestions(self, question: str) -> list[str]:
        out = self._json(SPLIT_PROMPT, question, "subquestions", SPLIT_SCHEMA, 600)
        subs = list(dict.fromkeys(q.strip() for q in out.get("subquestions", []) if q.strip()))[:8]
        return subs if len(subs) >= 2 else []

    def read(self, question: str, h: dict) -> dict | None:
        """The source's note, on its open-access text when there is one, else the abstract; None without either.
        h["read"] says which text was read, or why none was. A replay's hit already has its "text" and "read"."""
        if h.get("text") is None:
            body, failed = None, ""
            if h["open_access"]:
                try:
                    body = full_text(self.web, h["pmcid"])
                except httpx.HTTPError as e:
                    failed = f"; full text failed: {type(e).__name__}"
            text = "\n\n".join(x for x in (h["abstract"], body) if x)[:READ_CHARS]
            kind = "label" if h["source"] == "openfda" else "abstract"
            h["text"], h["read"] = text, ("full text" if body else kind if text else "no text") + failed
        text = h["text"]
        if not text:
            return None
        note = self._json(READ_PROMPT + self.rules("reader"), f"Question: {question}\n\nSource: {h['title']} ({h['year']})\n\n{text}",
                          "note", READ_SCHEMA, 600, self.reader)
        return {**note, "year": h["year"]}

    def listing(self, notes: list[dict]) -> str:
        return "\n\n".join(
            (f"Sub-question: {n['sub']}\n" if n.get("sub") and (i == 1 or notes[i - 2].get("sub") != n["sub"]) else "")
            + f"[{i}] {n['study_type']}, n={n['n']}, {n['population']}, {n['year']}"
            f"{' (preprint)' if n.get('preprint') else ''}\n{n['fact']}\nQuotes: " + " | ".join(n["quotes"])
            for i, n in enumerate(notes, 1))

    def review(self, question: str, notes: list[dict], text: str) -> list[dict]:
        """The reviewer's flags on the answer, {"n", "sentence", "problem"}."""
        numbered = sentences(text)
        body = "\n".join(f"{i}. {x}" for i, x in enumerate(numbered, 1))
        d = ddx.call(self.reviewer_client, self.reviewer.url,
                     [{"role": "system", "content": REVIEW_PROMPT + self.rules("reviewer")},
                      {"role": "user", "content": f"Question: {question}\n\nNotes:\n\n{self.listing(notes)}\n\nAnswer:\n{body}"}],
                     model=self.reviewer.model, max_tokens=600, temperature=0, **self.seed)
        reply = THINK_RE.sub("", d["choices"][0]["message"].get("content") or "")
        return [{**f, "sentence": numbered[f["n"] - 1]} for f in parse_review(reply, len(numbered))]

    def reviewed(self, question: str, notes: list[dict], text: str):
        """The reviewer's flags, each judged by the writer from the notes; one rewrite on the valid ones. Yields
        {"review": {flags, valid}}; returns the text."""
        flags = self.review(question, notes, text)
        valid: list[dict] = []
        if flags:
            lines = "\n".join(f'{f["n"]}. "{f["sentence"]}": {f["problem"]}' for f in flags)
            verdicts = self._json(FLAG_PROMPT, f"Question: {question}\n\nNotes:\n\n{self.listing(notes)}\n\n"
                                  f"Answer:\n{text}\n\nFlags:\n{lines}", "flags", FLAG_SCHEMA, 300, self.writer)
            ok = {v["n"] for v in verdicts.get("flags", []) if v.get("valid")}
            valid = [f for f in flags if f["n"] in ok]
        yield {"review": {"flags": flags, "valid": [f["n"] for f in valid]}}
        if valid:
            text = self.write(question, notes, fix=(text, [{"sentence": f["sentence"], "problem": f["problem"]} for f in valid]))
        return text

    def write(self, question: str, notes: list[dict], fix: tuple[str, list[dict]] | None = None) -> str:
        """The answer from the notes; with `fix` (the previous answer and the gate's failures), that answer rewritten."""
        if self.drafted:
            messages = [{"role": "system", "content": DRAFT_WRITE_PROMPT + self.rules("writer")},
                        {"role": "user", "content": f"Question: {question}\n\nDraft:\n{self.drafted}\n\n"
                                                    f"Notes:\n\n{self.listing(notes)}"}]
        else:
            prompt = LIST_WRITE_PROMPT if any(n.get("sub") for n in notes) else WRITE_PROMPT
            messages = [{"role": "system", "content": prompt + self.rules("writer")},
                        {"role": "user", "content": f"Question: {question}\n\nNotes:\n\n{self.listing(notes)}"}]
        if fix:
            lines = "\n".join(f'- "{f["sentence"]}": {f["problem"]}' for f in fix[1])
            messages += [{"role": "assistant", "content": fix[0]},
                         {"role": "user", "content": "A checker found these problems in your answer:\n" + lines +
                          "\nRewrite the whole answer with each one fixed: use only numbers the cited note has, cite "
                          "the note a claim comes from, say so when a source is a preprint, and "
                          + ("drop the number from a claim no note supports" if self.drafted else
                             "leave out a claim no note supports") + ". Keep everything else."}]
        client, url = self.via(self.writer)
        try:
            d = ddx.call(client, url, messages, max_tokens=self.max_tokens, temperature=0.3, **self.seed,
                         **({"model": self.writer.model} if self.writer and self.writer.model else {}))
        except (httpx.HTTPError, RuntimeError):
            if not (self.fallback and self.writer):
                raise
            log.warning("writer %s failed; the next one writes", self.writer.name)
            self.writer = self.first_loaded(self.writers[self.writers.index(self.writer) + 1:])
            return self.write(question, notes, fix)
        return THINK_RE.sub("", d["choices"][0]["message"].get("content") or "").strip()

    def records(self, sources: list[dict]) -> tuple[dict[str, str], list[str]]:
        """Record problems of the sources with a DOI, by id, and the ids whose record could not be fetched or that
        Crossref does not know (DataCite DOIs). A DOI that Crossref calls posted content marks its source a preprint."""
        def fetch(h: dict) -> dict | None:
            return crossref(self.web, h["doi"])
        with_doi = [h for h in sources if h.get("doi")]
        problems, unchecked = {}, []
        with ThreadPoolExecutor(max(1, len(with_doi))) as pool:
            futures = [(h, pool.submit(fetch, h)) for h in with_doi]
        for h, fut in futures:
            try:
                rec = fut.result()
            except httpx.HTTPError:
                unchecked.append(h["id"])
                continue
            if rec is None:
                unchecked.append(h["id"])
                continue
            if rec["type"] == "posted-content":
                h["preprint"] = True
            problem = record_problem(h, rec)
            if problem:
                problems[h["id"]] = problem
        return problems, unchecked

    def checked(self, question: str, notes: list[dict], sources: list[dict], text: str):
        """The gate: up to GATE_TURNS rewrites on its failures, then what still fails is stripped of citations and
        marked; only cited sources stay. Yields {"gate": {turn, failures, unchecked, text}} (text: the answer that turn
        checked); returns (text, sources)."""
        problems, unchecked = self.records(sources)
        for h, n in zip(sources, notes):
            n["preprint"] = h["preprint"]
        for turn in range(GATE_TURNS + 1):
            failures = check(text, sources, problems, question)
            yield {"gate": {"turn": turn, "failures": failures, "unchecked": unchecked, "text": text}}
            if not failures:
                break
            if turn < GATE_TURNS:
                text = self.write(question, notes, fix=(text, failures))
            else:
                text = strip_failed(text, failures)
        return keep_cited(text, sources)

    def run(self, question: str, trace: bool = False) -> Iterator[dict]:
        """Yields {"loading"} while the model loads, {"split": sub-questions} for a split question, {"plan"}, {"replan"} with rounds=2, {"search_failed"} per query that failed, {"hits"}, per source a {"note"} or {"skipped": {source, read}}, then
        {"answer": {text, sources, seconds, stages}}; stages are the seconds of plan, search, read, write and check
        (reviewer and gate). With `trace`, each note carries the text it was read on (eval only)."""
        t0 = time.monotonic()
        yield from self.wait_loaded()
        def planned() -> tuple[list[str], list[dict]]:
            subs = self.subquestions(question) if self.split else []
            return subs, [{**q, "sub": s} for s in subs for q in self.plan(s)] if subs else self.plan(question)
        try:
            subs, queries = planned()
        except RuntimeError as e:
            if not loading(e):
                raise
            yield from self.wait_loaded()
            subs, queries = planned()
        stages = {"plan": round(time.monotonic() - t0, 2)}
        if subs:
            yield {"split": subs}
        yield {"plan": queries}
        def fetch(q: dict) -> tuple[list[dict], str | None]:
            try:
                if q["kind"] == "label":
                    return label(self.web, q["query"]), None
                return search(self.web, q["query"], sort=q.get("sort")), None
            except httpx.HTTPError as e:
                return [], f"{type(e).__name__}: {str(e)[:200]}"
        with ThreadPoolExecutor(max(1, min(SEARCH_WORKERS, len(queries)))) as pool:
            fetched = list(pool.map(fetch, queries))
        if self.rounds > 1 and not subs:
            more = self.replan(question, queries, [h for h, _ in fetched], merge([h for h, _ in fetched], limit=self.keep))
            yield {"replan": more}
            with ThreadPoolExecutor(max(1, min(SEARCH_WORKERS, len(more)))) as pool:
                fetched += list(pool.map(fetch, more))
            queries = queries + more
        stages["search"] = round(time.monotonic() - t0 - stages["plan"], 2)
        for q, (_, error) in zip(queries, fetched):
            if error:
                yield {"search_failed": {"query": q["query"], "kind": q["kind"], "error": error}}
        if subs:
            hits, ids = [], set()
            for s in subs:
                for h in merge([h for q, (h, _) in zip(queries, fetched) if q["sub"] == s], limit=SUB_KEEP):
                    if h["id"] not in ids:
                        ids.add(h["id"])
                        hits.append({**h, "sub": s})
        else:
            hits = merge([h for h, _ in fetched], limit=self.keep)
        if self.hop and not subs:
            lap = time.monotonic()
            extra, event = self.hopped(question, hits)
            hits += extra
            stages["hop"] = round(time.monotonic() - lap, 2)
            yield {"hop": event}
        yield {"hits": [{k: v for k, v in h.items() if k != "abstract"} for h in hits]}
        yield from self.answer(question, hits, t0, trace, stages=stages)

    def hopped(self, question: str, hits: list[dict]) -> tuple[list[dict], dict]:
        """The papers the model picks from the citation hop of the kept hits (see `hop` and `pick`), as hits, and an
        event: papers linked, link or paper fetches that failed, candidates, picks."""
        pmids = [h["pmid"] for h in hits if h.get("pmid")]
        failed = []
        def fetch(pmid: str) -> dict | None:
            try:
                return links(self.web, pmid)
            except httpx.HTTPError as e:
                failed.append(f"{pmid}: {type(e).__name__}: {str(e)[:100]}")
                return None
        with ThreadPoolExecutor(max(1, min(SEARCH_WORKERS, len(pmids)))) as pool:
            links_of = {r["pmid"]: r for r in pool.map(fetch, pmids) if r}
        titles = {p: t for r in links_of.values() for p, t in r["titles"].items()}
        cands = [(p, *titles[p]) for p in hop(hits, links_of) if titles.get(p, [""])[0]]
        picks = pick(self.client, self.url, question, cands, self.seed) if cands else []
        papers = []
        for p in picks:
            try:
                papers += [h for h in search(self.web, f"EXT_ID:{p} AND SRC:MED", size=1) if h["abstract"] or h["open_access"]]
            except httpx.HTTPError as e:
                failed.append(f"{p}: {type(e).__name__}: {str(e)[:100]}")
        return papers, {"linked": len(links_of), "failed": failed, "candidates": len(cands), "picks": picks,
                        "added": [h["id"] for h in papers]}

    def answer(self, question: str, hits: list[dict], t0: float, trace: bool = False,
               stored: dict[str, dict] | None = None, stages: dict[str, float] | None = None) -> Iterator[dict]:
        """The loop from the merged hits on: notes, the answer, the gate. A replay passes hits with their stored
        "text" and "read" (the reader runs on that text), and for a writer replay `stored`, the notes by source id."""
        if self.fallback and self.writers:
            self.writer = self.first_loaded(self.writers)
            if self.writer is None:
                log.warning("research: no writer loaded (%s); the doctor writes",
                            ", ".join(f"{m.name} at {m.url or 'no url'}" for m in self.writers))
        self.drafted = self.draft(question) if self.draft else None
        if self.drafted is not None:
            yield {"draft": self.drafted}
        stages = dict(stages or {})
        lap = time.monotonic()
        notes, sources = [], []
        for h in hits:
            if h["retracted"]:
                h["read"] = "retracted"
                yield {"skipped": {"source": h["id"], "read": h["read"]}}
                continue
            if stored is not None:
                kept = stored.get(h["id"])
                note = {k: v for k, v in kept.items() if k not in ("source", "read", "text", "quotes_dropped")} if kept else None
            else:
                note = self.read(h.get("sub") or question, h)
            if note is None:
                yield {"skipped": {"source": h["id"], "read": h["read"]}}
                continue
            if self.gate:
                kept = [q for q in note["quotes"] if squash(q) and squash(q) in squash(h["text"])]
                note = {**note, "quotes": kept, "quotes_dropped": len(note["quotes"]) - len(kept)}
            yield {"note": {"source": h["id"], "read": h["read"], **note, **({"text": h["text"]} if trace else {})}}
            if note.get("relevant") and note.get("fact", "").strip():
                notes.append({**note, "preprint": h["preprint"], **({"sub": h["sub"]} if h.get("sub") else {})})
                h["strength"] = strength(note)
                sources.append(h)
        stages["read"] = round(time.monotonic() - lap, 2)
        if notes:
            lap = time.monotonic()
            text = self.write(question, notes)
            stages["write"] = round(time.monotonic() - lap, 2)
            lap = time.monotonic()
            if self.reviewer:
                text = yield from self.reviewed(question, notes, text)
            if self.gate:
                text, sources = yield from self.checked(question, notes, sources, text)
            if self.reviewer or self.gate:
                stages["check"] = round(time.monotonic() - lap, 2)
        else:
            text = self.drafted or "The sources found do not answer this question."
        listing = "\n".join(source_line(i, h) for i, h in enumerate(sources, 1))
        seconds = round(time.monotonic() - t0, 2)
        log.info("research hits=%d notes=%d out=%d s=%.1f", len(hits), len(notes), len(text), seconds)
        yield {"answer": {"text": text + ("\n\nSources:\n" + listing if listing else "")
                                  + ("\n\n" + OWN_KNOWLEDGE if self.drafted else ""),
                          "sources": [{k: h[k] for k in ("id", "pmid", "pmcid", "doi", "title", "year", "types",
                                                          "preprint", "retracted", "read", "source", "strength")} | ({"set_id": h["set_id"]} if "set_id" in h else {})
                                      for h in sources],
                          "seconds": seconds, "stages": stages,
                          "writer": self.writer.name if self.writer else None}}
