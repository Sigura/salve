# Research answers: plan

Plan for the research loop that Prompt 4 ("rules files and a gate for salve's research") builds on; each step lands
as its own commit with its numbers in `docs/doctor-model.md`.

Status (2026-12-06, 10:00): steps 1 and 2 merged (#2-#8); steps 3-6, the search ranking and the eval tooling in #9
and #10 (merged); the citation hop and the support-judge check in #12 (open). Results, each against its written
expectation in `docs/doctor-model.md` (overall table: its section "scores against expectations"):
- Kept: citation-sorted twin queries (held out: fact right 0.261 -> 0.439, quality 0.434 -> 0.604) and the Europe PMC
  retry (dev: failed-query runs 30 -> 3 of 90, fact right +0.056, quality +0.077).
- Off, recorded: the gate (catches 0.04 of unsupported sentences; opt-in), 12 kept sources (held out found +0.033,
  interval touching 0; `KEEP=N` switch), the draft-first writer (dev +0.022; `--draft` opt-in), the reviewer (not
  measured: quality only).
- Out on dev: writer rules for numbers not in the cited text (fact right -0.011) and for overclaims (+-0.000), each
  with 2 questions worse; three planner wordings (the concepts rule, prompt B, kind-aware prompt C: found +0.04 to +0.08, each
  losing 2-3 questions); more hits per query (pages of 10-100 add 2 questions, ranks 5-24 never hold the reference);
  the word rerank (6 questions lost); the citation hop ranked by link count (+1 question).
- Passes on dev (search replay): the **citation hop picked by the doctor**: the reference lists of the 8 kept papers
  hold the reference on 27 of the 39 dev paper runs no query's top 100 reaches; the doctor reads the titles and picks
  2: reference kept 21 -> 45 of 81 runs, 7 -> 15 of 27 questions, none lost. In the loop as `HOP=1` (opt-in); its
  full dev row (fact right) runs, then a held-out row if it passes.
- The support judge (quality): on 85 hand-labelled sentences none of three judges is good enough (wrong among its
  "no": base 42%, quote 23%, think 26%; bar 10%); a fourth (quote with thinking) runs. Quality numbers carry that
  caveat; fact right does not use this judge.
- Held out (2026-12-05): the hop passes its bar against the current loop (fact right 0.461 -> 0.667, +0.206,
  interval +0.106 to +0.311, 3 questions worse), so it is admitted, on by default.
- Stop criterion met with the hop: on held out the loop with the hop beats the doctor alone (0.667 vs 0.517, +0.150,
  interval +0.039 to +0.267); without it the doctor alone was ahead (0.517 vs 0.461). Ending opt-in is the owner's call.
  On dev the loop's fact right is 0.83 on runs where the search keeps the reference and 0.38 where it does not (the
  doctor alone: 0.43), so retrieval is the main limit.
- Doctor vs deepseek (dev only): MedQA letter-only deepseek 78.0% vs the doctor 82.3% (−4.3, interval −9.7 to
  +0.7): the doctor does not trail on knowledge.
- Support judge on 125 hand labels (2026-12-05): none of the four passes (wrong among "no" 35-53%; `quote` best,
  balanced accuracy 0.80); `base` stays, quality keeps its caveat.
- The reviewer (step 5, Qwen3.8) against the 125 labels: balanced accuracy 0.500 (flags 17 sentences in 85 answers),
  under the 0.55 bar: no dev row, stays off.
- Each model alone on the dev research questions (5 b), two judges: deepseek alone 0.622 vs the doctor alone 0.433
  (judge 1, +0.189, interval +0.067 to +0.322) and 0.422 vs 0.300 (judge 2, +0.122, +0.011 to +0.233): deepseek ahead
  under both, so the doctor's own knowledge limits the free-text answers (MedQA letter-only said otherwise).
- deepseek as the writer (dev replays on `research-dev-hop`'s notes, fact right only so far, 2026-12-06): against the
  doctor writing (0.567), deepseek writing +0.089 / +0.067 (judge 1 / 2), deepseek revising its own answer +0.133 /
  +0.178, the doctor revising its own −0.033 / −0.033; B and C each have one interval touching 0: under the bar,
  quality not scored. Next (owner): quality on A/B/C (~16-18 h on DeepSeek), and whether B gets a held-out look.
  Owner: `/research` opt-in or not; the quality judge `base` → `quote`.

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
2. **Search**: Europe PMC per query (each non-recent query also as a citation-sorted twin on title and abstract), top
   hits merged round robin by PMID/DOI, with year, type, preprint and retraction flags; Europe PMC calls retried on
   5xx and dropped connections.
   **Citation hop** (opt-in, `Research(hop=True)`, `HOP=1` in the eval): the reference lists (up to 100) and the 25 most
   cited citing papers of the 8 kept papers, ranked by how many kept papers link to each; the doctor reads the titles
   in rounds of 120 and picks 2, which are fetched and go to the reader after the 8.
3. **Reader** (doctor): per kept source (at most 8), on the open-access text when there is one, else the abstract:
   a note `{fact, quotes[], study_type, n, population, year}`; quotes must be verbatim.
4. **Writer** (doctor): the answer from the notes only, each claim with `[n]`; the sources listed.
5. **Gate** (deterministic, no model): `[n]` resolve to read sources and every source is cited; quotes are found in
   the stored text; numbers with units or `%` in a cited sentence are found in that source; DOI/PMID records exist
   and title, year and type match; preprints called preprints; retracted papers not cited. Failures go back to the
   writer as exact lines, at most 2 fix turns; what still fails loses its citation and is marked as the model's own
   knowledge.
6. **Reviewer** (another model than the writer, from `SALVE_PANEL`): question, notes and answer only; `OK` or at most
   10 lines of `sentence N: problem -> fix`. Each flag is judged before a rewrite. **Closed** (2026-12-05): balanced
   accuracy 0.500 on 125 hand labels, under its 0.55 bar; llm_coder's reviewer scored 0.50 too and joining only after
   a failure gave no gain there, so it is not reopened without a new idea.

Rules files `salve/rules/{planner,reader,writer,reviewer}.md` are appended to each role's prompt, start empty and get
lines only from counted failures (Prompt 4, step 3). Four rules were tried (planner concepts, writer numbers, writer
overclaims, planner prompts B/C), all out; no more prompt rules for the doctor as planner or writer without a new idea.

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
- Search replays without the doctor's answers (dev paper runs, stored planner queries): `retrieval` (pool depth,
  cuts, the citation hop by link count; caches `retrieval.jsonl`, `links.jsonl`, writes `hop.jsonl`) and `hop-pick`
  (the doctor's picks from the hop, `HOP_PICK=1`). `SEARCH_ONLY=1` stops a run after the search.
- The support judge is checked on hand labels: `support-check` (`scripts/research_support_check.sh`, `VARIANTS` of
  `SUPPORT_JUDGES`) against `support_labels.jsonl`; bar <= 10% wrong among its "no" and >= 38 of 45 found.
- `scripts/research_status.sh`: one status of all labels and services (traces, scored, fact right, found per kind,
  each judge's support-check row, the judge service's health), for the 30-minute reports.

## Order

1. Hosts, Europe PMC and Crossref clients, the loop without gate or reviewer, `POST /research`; tests on recorded
   responses.
2. The 90-question set; openFDA labels as a source in the loop; the eval with traces; baseline row (3 seeds).
3. The gate, first replayed over stored answers (catch share, zero false alarms on reference answers), then the row
   with and without it.
4. Failure counts per role (dev only), rules files, their replay and end-to-end rows (held out).
5. The reviewer: replay balanced accuracy, then end to end. Closed after the replay (0.500); no end-to-end row.
6. `salve/AGENTS.md` (under 40 lines): how to run the eval and replays, how a rule gets in and out, what the gate
   checks, the standing rules.

7. Queued (owner, 2026-12-03): deepseek-v4.1-flash as the reader, dev replay (`research-dev-read-ds` against
   `research-dev-write`); if it passes, deepseek as planner and reader in a full dev row. Done 2026-12-04: fact
   right −0.011 (interval −0.100 to +0.078): out; the planner + reader row is not run.
8. Done (owner's go, 2026-12-04): the citation hop on held out, paired with the current loop (`research-retry`,
   `research-hop`); its only held-out look, bar set before the runs. 2026-12-05: passes (+0.206), on by default.
9. Queued last (owner, 2026-12-04): the doctor (E) against deepseek-v4.1-flash, dev only (choosing a model is a
   decision): (a) MedQA 300 letter-only knowledge, `eval/run_eval.py knowledge` on deepseek's server, no judge;
   (b) each model alone without search on the 30 dev research questions, 3 seeds, fact right against the reference
   answers (doctor alone 0.433), cross-checked by stock Qwen3.8 as a second judge since deepseek judges its own
   answers; `ANSWER_ID` switch in `scripts/research_eval.sh`. Expectations before each. (a) done 2026-12-05:
   deepseek 78.0% vs 82.3%; (b) expectation committed, queued.
10. Done on fact right (2026-12-06 23:22, under the bar; quality open): deepseek-v4.1-flash as the writer, dev writer replays on `research-dev-hop`'s notes
   (the doctor, deepseek, deepseek revising its own answer alone), both judges; a passing arm gets one held-out row
   before it becomes the app's writer setting. Held out (2026-12-08): B vs A +0.011 / −0.006 (judge 1 / 2), fails the
   stay bar; the doctor is the app's writer again (owner, 2026-12-08).

Decided: the loop runs on local models only; the doctor (E) writes. Closed, not reopened without a new idea
(2026-12-13, with llm_coder's results): the reviewer in the loop and the reviewer only on failure, the support judges
as a gate, thinking for a checking role, token confidence as a flag for weak sentences or as a hint to the writer or a
reviewer (llm_coder: AUC 0.55, no gain as a hint; the differential's option probabilities are not affected), more
prompt rules for the doctor. Open: whether PubMed eutils is allowed.
