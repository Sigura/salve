# Test results in plain words

What salve tested, what each test was compared against, and what came out of it. Written for readers outside the
project. Every number, and how it was measured, is in [doctor-model.md](doctor-model.md) (model choice) or
[results/](results/research-scores.md) (research loop), in the section with the same name. The plan is in
[research-plan.md](research-plan.md).

Status at 2026-12-08 10:00.

## The words used below

| word | meaning |
|---|---|
| the doctor | the local medical model that answers in the app: Reasoning-Medical 27B (Q5_K_M imatrix quant) |
| `/research` | the app's mode that searches the medical literature (Europe PMC, drug labels) and answers with citations |
| the loop | `/research` step by step: plan search terms → search → read the sources → write the answer → check it |
| research questions | 90 medical questions (treatment, diagnosis, risk), each with a known reference paper and the fact it must give |
| dev / held out | dev = 30 questions we may look at and tune on; held out = 60 questions never used to tune anything; a change counts only when it holds on held out |
| fact right | share of answers that state the reference fact correctly (1.0 = every answer right) |
| found | share of runs where the search keeps the reference paper |
| quality | share of the answer's cited sentences that the cited paper actually supports |
| judge | a large model (deepseek-v4.1-flash) that grades the answers; judge 2 (Qwen3.8) is a second grader for checking judge 1 |
| interval | the 95% range of the measured difference; "above 0" means the gain is real, "spans 0" means it may be noise |
| MedQA | 300 multiple-choice medical exam questions (letter answer only) |

Each test had its expected result and its pass bar written down and committed before it ran.

## 1. Choosing and running the doctor model

| what was tested | compared with | result | verdict |
|---|---|---|---|
| Which model knows most medicine (MedQA) | MedGemma, stock Qwen3.8 | Reasoning-Medical 82.7%, MedGemma 67.0%, Qwen3.8 76.7% | ✅ Reasoning-Medical becomes the doctor |
| "Thinking" mode on | thinking off | same answers (10/10 either way), twice the wait; the Qwen3.8 builds run out of tokens | ❌ no use, stays off |
| Uncensored (abliterated) builds | the original builds | no measurable knowledge loss (76.0 vs 76.7; 64.7 vs 67.0) | ➖ harmless; put on hold by the owner |
| 4 answers at once on one card | 1 at a time | 1.25× more answers per hour, but each answer is 4-7× slower | ➖ trade-off, not used for chat |
| Smaller quant Q5_K_M imatrix | static Q4_K_M | closer to the full model (KLD 0.013 vs 0.041), same scores, 18.7 GB | ✅ used |
| Ways to state confidence: a calibrated scoring pass | a single answer; repeated answers; "surest try" | only the calibrated pass helps: +4 points top-1 diagnosis, better-calibrated percentages; repeats lose or tie at 6-12× the time | ✅ calibrated pass used; ❌ repeats |
| A panel of 3 models (`/consilium`) | the doctor alone with the calibrated pass | same answers (MedQA 85 vs 85); better calibrated percentages (Brier −0.05); twice the time | ➖ optional, not default (a separate PR deploys it) |
| Speculative decoding (MTP) | without it | 58% faster writing (31 → 50 tokens/s), same answers, +0.9 GB | ✅ on |
| Merging similar diagnoses in the list | hand check of 50 | 2 clear errors in 50 (4%) | ✅ kept, known small error |
| The doctor against deepseek on MedQA | deepseek-v4.1-flash | doctor 82.3%, deepseek 78.0% (−4.3, interval −9.7 to +0.7) | ✅ the doctor does not trail on exam knowledge |
| Each model alone on the free-text research questions (dev, no search) | the doctor alone | deepseek ahead under both judges (+0.189 and +0.122, intervals above 0) | ⚠️ the doctor's own knowledge limits free-text answers |

## 2. Finding the right paper (search)

The biggest limit: when the search keeps the reference paper, the answers are mostly right (0.83 on dev); when it
does not, they are no better than the doctor alone (0.38-0.43).

| what was tested | compared with | result | verdict |
|---|---|---|---|
| Each query also sorted by citations ("cited" twin queries) | plain relevance search | held out: found 0.117 → 0.267, fact right 0.261 → 0.439, quality 0.434 → 0.604 | ✅ kept |
| Retry Europe PMC on server errors | no retry | dev: runs with failed queries 30 → 3 of 90; fact right +0.056 | ✅ kept (+64% time) |
| **Citation hop picked by the doctor**: look through the reference lists of the kept papers and let the doctor pick 2 | the loop without it | dev: reference kept on 21 → 45 of 81 runs; **held out: found 0.267 → 0.556, fact right 0.461 → 0.667 (+0.206, interval +0.106 to +0.311)**, 3 of 60 questions worse | ✅ **main win, on by default** |
| The loop with the hop | the doctor alone, no search | held out: 0.667 vs 0.517, +0.150 (interval +0.039 to +0.267) | ✅ first time the loop beats the doctor alone |
| Keep 12 papers instead of 8 | 8 papers | held out: found +0.033 (interval touches 0), +67% time | ❌ not worth it |
| Three new wordings of the search-term prompt (concepts rule, prompt B, kind-aware prompt C) | the current prompt | found +0.04 to +0.08, but each lost 2-3 questions | ❌ out |
| More results per query (pages of 10-100) | top 5 | adds 2 questions out of 27; ranks 5-24 never hold the reference | ❌ out |
| Re-ranking hits by word overlap | current order | 6 questions lost | ❌ worse |
| Citation hop ranked by link count (no doctor) | the loop | +1 question | ❌ out; the doctor's pick replaced it |

## 3. Writing and checking the answer

| what was tested | compared with | result | verdict |
|---|---|---|---|
| Rule for the writer: no numbers missing from the cited paper | no rule | dev fact right −0.011, 2 questions worse | ❌ out |
| Rule for the writer: no overclaiming | no rule | dev ±0.000, 2 questions worse | ❌ out |
| Draft first, then revise with the sources | write from the sources directly | dev +0.022 | ❌ not admitted (opt-in only) |
| Deterministic checker (citations, quotes, numbers) | no checker | catches only 4% of unsupported sentences | ➖ opt-in only |
| A second model as reviewer (Qwen3.8) | hand labels on 125 sentences | balanced accuracy 0.50 (flags 17 sentences in 85 answers; chance level) | ❌ stays off |
| deepseek reads the papers (reader role) | the doctor reads | dev fact right −0.011; marks 42% more notes relevant with no effect on answers | ❌ out, the doctor keeps reading |
| deepseek writes the answer (writer role), dev | the doctor writes | fact right +0.089 (judge 1) / +0.067 (judge 2), one interval touching 0; quality 0.863 vs 0.831 | ⚠️ promising on dev, so tested on held out |
| **deepseek writes the answer, held out** | the doctor writes | fact right +0.011 (judge 1, −0.044 to +0.067) and −0.006 (judge 2, −0.033 to +0.022); ~74 s vs ~10 s per answer | ❌ **no difference on held out; fails the stay bar**: the doctor writes again (owner, 2026-12-08). Quality still being scored |
| deepseek revises its own answer with the sources | the doctor writes | dev fact right +0.133 / +0.178, but quality 0.674 vs 0.845 (keeps unsupported claims) | ❌ worse quality |
| The doctor revises its own answer with the sources (control) | the doctor writes | −0.033 under both judges | ❌ no use; showed that the gain above came from deepseek, not from revising |

## 4. Checking the graders

| what was tested | compared with | result | verdict |
|---|---|---|---|
| Four prompts for the "is this sentence supported" judge | 125 hand-labelled sentences | wrong on 35-53% of its "unsupported" calls (bar: 10%); best balanced accuracy 0.80 | ❌ none passes; quality numbers carry this caveat, fact right does not use this judge |
| Re-labelling the 85 old hand labels blind | the first labels | same label on 86% | ➖ labels are fairly stable; the judge is the main problem |
| Judge 2 (Qwen3.8) against judge 1 (deepseek) on fact right | each other | same direction on every dev comparison; agree on 81% of verdicts; on the held-out writer check opposite signs, both near 0 | ✅ used as a cross-check |

## Positive findings (keep)

- **The doctor model**: Reasoning-Medical 27B, Q5_K_M imatrix, with speculative decoding (58% faster) and the
  calibrated confidence pass (+4 points top-1 diagnosis).
- **Citation hop picked by the doctor**: the largest gain measured. On held out, fact right 0.461 → 0.667, and the
  research loop now beats the doctor answering alone (+0.150). On by default in `/research`.
- **Citation-sorted twin queries and the Europe PMC retry**: both kept, both raise fact right.
- **The doctor holds its own on exam knowledge** against the much larger deepseek (MedQA 82.3% vs 78.0%).

## No use, worse, or not worth the cost

- **Worse**: word-overlap re-ranking (6 questions lost); deepseek revising its own answer (quality 0.17 lower).
- **No measurable gain**: thinking mode, writer rules (numbers, overclaims), draft-then-revise, three search-prompt
  wordings, more hits per query, link-count hop, deepseek as reader, the Qwen3.8 reviewer, and, on held out, deepseek
  as writer.
- **Not worth the cost**: 12 papers instead of 8 (+67% time for +0.033); 4 answers at once (each 4-7× slower); the
  panel by default (twice the time, same answers).
- **Open problem**: no automatic judge of "is this sentence supported" is good enough yet, so quality numbers are
  rough; fact right is the reliable number.

## Running and open

- Quality (judge 1) of the held-out writer check, seed 0: B 34 of 60 scored at 10:42 (on those 34, the doctor 0.787,
  deepseek 0.804), ETA ~12:05. It cannot change the decision: fact right already failed the stay bar.
- Decided 2026-12-08: the app's research writer is the doctor again.
- Still the owner's call: quality judge `base` → `quote` (would rescore every row).
- Next: the panel by default (#13); reading 2-3 papers at once to cut `/research` time. Other writers on one card
  (Qwen3.8, Baichuan-M2) are on hold: on held out the writer made no difference.
