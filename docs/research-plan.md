# Research answers: plan

Plan for the research loop that Prompt 4 ("rules files and a gate for salve's research") builds on; each step lands
as its own commit with its numbers in `docs/doctor-model.md`.

Status (2026-12-03): steps 1 and 2 merged (#2-#8); steps 3-6, the search ranking and the eval tooling are in #9.
Results, each against its written expectation in `docs/doctor-model.md`:
- Kept: citation-sorted twin queries (held out: fact right 0.261 -> 0.439, quality 0.434 -> 0.604) and the Europe PMC
  retry (dev: failed-query runs 30 -> 3 of 90, fact right +0.056, quality +0.077).
- Off, recorded: the gate (catches 0.04 of unsupported sentences; opt-in), 12 kept sources (held out found +0.033,
  interval touching 0; `KEEP=N` switch), the planner-concepts rule (out on dev), the draft-first writer (dev +0.022
  against the current writer; `--draft` opt-in), the reviewer (not measured: quality only).
- Stop criterion not met: on held out the doctor alone (0.517) beats the loop (0.439), so `/research` stays opt-in.
  Where the search keeps the reference the loop is far ahead (dev 0.83 vs 0.45); 39/81 dev paper runs never have it
  in any query's top 100, so retrieval (the planner) is the main limit.
- Next: writer rules for numbers not in the cited text (5 dev questions) and unsupported cited sentences (25), then
  the planner prompt.

## Hosts

`salve/hosts.txt` lists the only hosts the research code may call; a test fails when code names another.

| host | for | reachable from the devbox (2026-11-30) |
|---|---|---|
| `www.ebi.ac.uk` | Europe PMC: search (PubMed and preprints), abstracts, open-access full text, publication type, retraction flag | yes |
| `api.crossref.org` | DOI records: title, year, type, retraction and correction notices | yes |
| `api.fda.gov` | drug labels (dosing, warnings) | yes |
| `eutils.ncbi.nlm.nih.gov` | PubMed itself; optional, Europe PMC covers it | no (`devbox net allow eutils.ncbi.nlm.nih.gov`) |

Only the search terms leave the machine, never the question or the conversation.

## The loop (`src/salve/research.py`)

1. **Planner** (doctor): the question to 3-6 term queries as JSON: generic names, one query for harms, one for a
   guideline or review, one restricted to the last 5 years.
2. **Search**: Europe PMC per query, top hits merged by PMID/DOI, with year, type, preprint and retraction flags.
3. **Reader** (doctor): per kept source (at most 8), on the open-access text when there is one, else the abstract:
   a note `{fact, quotes[], study_type, n, population, year}`; quotes must be verbatim.
4. **Writer** (doctor): the answer from the notes only, each claim with `[n]`; the sources listed.
5. **Gate** (deterministic, no model): `[n]` resolve to read sources and every source is cited; quotes are found in
   the stored text; numbers with units or `%` in a cited sentence are found in that source; DOI/PMID records exist
   and title, year and type match; preprints called preprints; retracted papers not cited. Failures go back to the
   writer as exact lines, at most 2 fix turns; what still fails loses its citation and is marked as the model's own
   knowledge.
6. **Reviewer** (another model than the writer, from `SALVE_PANEL`): question, notes and answer only; `OK` or at most
   10 lines of `sentence N: problem -> fix`. Each flag is judged before a rewrite. Added only if its replay row pays.

Rules files `salve/rules/{planner,reader,writer,reviewer}.md` are appended to each role's prompt, start empty and get
lines only from counted failures (Prompt 4, step 3).

Served as `POST /research` (SSE: plan, hits, notes, gate results, answer), `/research QUESTION` in the bot, a toggle
on the chat page. Real conversations never go to disk; eval runs store their whole trace.

## Eval (`eval/data/research.jsonl`, `eval/research_eval.py`)

- 90 questions, 30 each of treatment and dosing, diagnosis and tests, risk and prognosis, worded as a patient or
  clinician would ask, without the title words of the reference. Each has a reference (Europe PMC record, or for a
  third of the treatment questions an openFDA label section), the fact it must carry, and the sentence holding it,
  verbatim in the abstract, open-access full text or label section (`eval/research_set.py check`).
- `dev` (10 per kind): failures are counted and rules written from these only. `heldout` (20 per kind): every
  result row; never used to write a rule. 15 held-out references (5 per kind) audited by hand.
- Scores per question: reference found, fact right, quality (share of cited sentences the cited text supports),
  seconds. 3 seeds; mean with per-seed values, solved in all seeds, paired bootstrap interval per question.
- Traces in `eval/results/research/<label>/seed<k>/<id>.json`; replays per role (planner, reader, writer, reviewer)
  run on them.

## Order

1. Hosts, Europe PMC and Crossref clients, the loop without gate or reviewer, `POST /research`; tests on recorded
   responses.
2. The 90-question set; openFDA labels as a source in the loop; the eval with traces; baseline row (3 seeds).
3. The gate, first replayed over stored answers (catch share, zero false alarms on reference answers), then the row
   with and without it.
4. Failure counts per role (dev only), rules files, their replay and end-to-end rows (held out).
5. The reviewer: replay balanced accuracy, then end to end.
6. `salve/AGENTS.md` (under 40 lines): how to run the eval and replays, how a rule gets in and out, what the gate
   checks, the standing rules.

Decided: the loop runs on local models only; the doctor (E) writes, another scored panel model (MedGemma or stock
Qwen3.8) reviews, and the switched pair is measured too. Open: whether PubMed eutils is allowed.
