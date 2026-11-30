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
from typing import Callable, Iterator

import httpx

from salve import ddx
from salve.pipeline import THINK_RE, loading

log = logging.getLogger("salve")

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
CROSSREF = "https://api.crossref.org"
FDA = "https://api.fda.gov/drug/label.json"
PER_QUERY = 5
MAX_SOURCES = 8
READ_CHARS = 12000
REVIEW_TYPES = ("Review", "Systematic Review", "Meta-Analysis", "Guideline", "Practice Guideline")
TAG_RE = re.compile(r"<[^>]+>")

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


def search(web: httpx.Client, query: str, size: int = PER_QUERY, sort: str | None = None) -> list[dict]:
    r = web.get(f"{EPMC}/search", params={"query": query, "format": "json", "resultType": "core", "pageSize": size,
                                          **({"sort": sort} if sort else {})})
    r.raise_for_status()
    return [hit(x) for x in r.json().get("resultList", {}).get("result", [])]


def label(web: httpx.Client, generic: str) -> list[dict]:
    """The newest openFDA label of the drug with a dosage section, as a hit whose text is that section; a
    single-ingredient label before a combination; [] when openFDA has none."""
    name = re.sub(r"[^\w\s-]", "", generic).strip()
    if not name:
        return []
    r = web.get(FDA, params={"search": f'openfda.generic_name:"{name}" AND _exists_:dosage_and_administration',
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


def source_line(n: int, h: dict) -> str:
    if h["source"] == "openfda":
        return f"[{n}] {h['title']} ({h['year']}). DailyMed setid {h['set_id']}"
    ids = ", ".join(x for x in (f"PMID {h['pmid']}" if h["pmid"] else "", f"doi:{h['doi']}" if h["doi"] else "") if x)
    flags = "".join([" (preprint)" if h["preprint"] else "", " (retracted)" if h["retracted"] else ""])
    return f"[{n}] {h['title']} ({h['year']}){flags}. {ids}"


class Research:
    def __init__(self, client: httpx.Client, url: str, web: httpx.Client | None = None, max_tokens: int = 1500,
                 wait_loaded: Callable[[], Iterator[dict]] = lambda: iter(()), seed: int | None = None):
        """`wait_loaded` is Pipeline.wait_loaded: {"loading"} events until the model server is up. `seed` goes with
        every model call (the eval's seeds)."""
        self.client = client
        self.seed = {"seed": seed} if seed is not None else {}
        self.wait_loaded = wait_loaded
        self.url = url
        self.web = web or httpx.Client(timeout=httpx.Timeout(60, connect=10), headers={"User-Agent": "salve/0.1"})
        self.max_tokens = max_tokens

    def _json(self, system: str, user: str, name: str, schema: dict, max_tokens: int) -> dict:
        d = ddx.call(self.client, self.url, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                     max_tokens=max_tokens, temperature=0, **self.seed,
                     response_format={"type": "json_schema", "json_schema": {"name": name, "schema": schema}})
        choice = d["choices"][0]
        raw = choice["message"].get("content") or ""
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"{name} returned no JSON ({choice.get('finish_reason')}): {raw[:200]!r}") from e

    def plan(self, question: str) -> list[dict]:
        out = self._json(PLAN_PROMPT, question, "queries", PLAN_SCHEMA, 400)
        year = date.today().year
        queries = []
        for q in [q for q in out.get("queries", []) if q.get("terms", "").strip()][:6]:
            terms = q["terms"].strip()
            queries.append({**q, "query": query_string(terms, q["kind"], year)})
            # Europe PMC's default ranking favours the newest papers; the most cited ones on the same terms in title
            # or abstract bring back the classic trials and reviews.
            if q["kind"] != "recent":
                queries.append({**q, "query": query_string(f"TITLE_ABS:({terms})", q["kind"], year), "sort": "CITED desc"})
        drugs = list(dict.fromkeys(d.strip().lower() for d in out.get("drugs", []) if d.strip()))[:3]
        return [{"terms": d, "kind": "label", "query": d} for d in drugs] + queries

    def read(self, question: str, h: dict) -> dict | None:
        """The source's note, on its open-access text when there is one, else the abstract; None without either.
        h["read"] says which text was read, or why none was."""
        body, failed = None, ""
        if h["open_access"]:
            try:
                body = full_text(self.web, h["pmcid"])
            except httpx.HTTPError as e:
                failed = f"; full text failed: {type(e).__name__}"
        text = "\n\n".join(x for x in (h["abstract"], body) if x)[:READ_CHARS]
        kind = "label" if h["source"] == "openfda" else "abstract"
        h["text"], h["read"] = text, ("full text" if body else kind if text else "no text") + failed
        if not text:
            return None
        note = self._json(READ_PROMPT, f"Question: {question}\n\nSource: {h['title']} ({h['year']})\n\n{text}",
                          "note", READ_SCHEMA, 600)
        return {**note, "year": h["year"]}

    def write(self, question: str, notes: list[dict]) -> str:
        listing = "\n\n".join(
            f"[{i}] {n['study_type']}, n={n['n']}, {n['population']}, {n['year']}"
            f"{' (preprint)' if n.get('preprint') else ''}\n{n['fact']}\nQuotes: " + " | ".join(n["quotes"])
            for i, n in enumerate(notes, 1))
        d = ddx.call(self.client, self.url, [{"role": "system", "content": WRITE_PROMPT},
                                             {"role": "user", "content": f"Question: {question}\n\nNotes:\n\n{listing}"}],
                     max_tokens=self.max_tokens, temperature=0.3, **self.seed)
        return THINK_RE.sub("", d["choices"][0]["message"].get("content") or "").strip()

    def run(self, question: str, trace: bool = False) -> Iterator[dict]:
        """Yields {"loading"} while the model loads, {"plan"}, {"search_failed"} per query that failed, {"hits"}, per source a {"note"} or {"skipped": {source, read}}, then
        {"answer": {text, sources, seconds}}. With `trace`, each note carries the text it was read on (eval only)."""
        t0 = time.monotonic()
        yield from self.wait_loaded()
        try:
            queries = self.plan(question)
        except RuntimeError as e:
            if not loading(e):
                raise
            yield from self.wait_loaded()
            queries = self.plan(question)
        yield {"plan": queries}
        def fetch(q: dict) -> tuple[list[dict], str | None]:
            try:
                if q["kind"] == "label":
                    return label(self.web, q["query"]), None
                return search(self.web, q["query"], sort=q.get("sort")), None
            except httpx.HTTPError as e:
                return [], f"{type(e).__name__}: {str(e)[:200]}"
        with ThreadPoolExecutor(max(1, len(queries))) as pool:
            fetched = list(pool.map(fetch, queries))
        for q, (_, error) in zip(queries, fetched):
            if error:
                yield {"search_failed": {"query": q["query"], "kind": q["kind"], "error": error}}
        hits = merge([h for h, _ in fetched])
        yield {"hits": [{k: v for k, v in h.items() if k != "abstract"} for h in hits]}
        notes, sources = [], []
        for h in hits:
            if h["retracted"]:
                h["read"] = "retracted"
                yield {"skipped": {"source": h["id"], "read": h["read"]}}
                continue
            note = self.read(question, h)
            if note is None:
                yield {"skipped": {"source": h["id"], "read": h["read"]}}
                continue
            yield {"note": {"source": h["id"], "read": h["read"], **note, **({"text": h["text"]} if trace else {})}}
            if note.get("relevant") and note.get("fact", "").strip():
                notes.append({**note, "preprint": h["preprint"]})
                sources.append(h)
        if notes:
            text = self.write(question, notes)
        else:
            text = "The sources found do not answer this question."
        listing = "\n".join(source_line(i, h) for i, h in enumerate(sources, 1))
        seconds = round(time.monotonic() - t0, 2)
        log.info("research queries=%d hits=%d notes=%d out=%d s=%.1f", len(queries), len(hits), len(notes), len(text), seconds)
        yield {"answer": {"text": text + ("\n\nSources:\n" + listing if listing else ""),
                          "sources": [{k: h[k] for k in ("id", "pmid", "pmcid", "doi", "title", "year", "types",
                                                          "preprint", "retracted", "read", "source")} | ({"set_id": h["set_id"]} if "set_id" in h else {})
                                      for h in sources],
                          "seconds": seconds}}
