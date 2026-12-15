# salve research loop: working rules

Loop: `src/salve/research.py` (planner -> Europe PMC/openFDA -> reader -> writer -> reviewer -> gate). Plan and
order: `docs/research-plan.md`. Every measurement and decision: `docs/results/` (index and scores in
`research-scores.md`); the model choice in `docs/doctor-model.md`.

## Standing rules
- Write the expected result in the newest `docs/results/research-*.md` before each batch of runs; compare after.
- The 60 held-out questions never shape a rule, prompt, threshold or check. Failures are counted on dev only.
- Loop roles run on local models only (the doctor writes; the reviewer is closed: root CLAUDE.md, "Tried, no gain").
- Only hosts in `salve/hosts.txt`; only search terms leave the machine. Eval traces go to disk, real conversations never.
- GPU 1 is the doctor's card; take any other free card, or wait.

## Eval (`eval/research_eval.py`, set `eval/data/research.jsonl`, check it with `eval/research_set.py check`)
- Full row: `devbox serve research-eval --llm local -- env SERVE_DEV=CUDAn LABEL=x [BASE=y] [GATE=1] [REVERSE=1]
  [REVIEWER_ID=id] [ANSWER_ID=id] [JUDGE=later|only] scripts/research_eval.sh` (held out, 3 seeds; `SPLIT=dev` for dev).
- `run`, `score`, `report --base` (paired, bootstrap interval, discordant runs; refuses labels whose recorded servers,
  rules or judge differ unless `--allow-diff`). Traces: `eval/results/research/<label>/seed<k>/`.
- Replays on stored traces: `replay --role reader|writer --source L --label N [--rules DIR] [--reader-url|--writer-url U]`, both arms (with and
  without the rule), then `score` and `report --label <with> --base <without>`; the planner's is a `run --rules DIR`. `gate --label L` (gate vs judge, reference answers must flag 0);
  `review --label L --reviewer-url U` (balanced accuracy of the reviewer's flags).
- Search replays (dev, no answers): `retrieval --label L`, then `hop-pick` (`HOP_PICK=1`); `HOP=1` runs the loop with
  the citation hop (the app runs it by default since its held-out pass). Support judge on hand labels: `scripts/research_support_check.sh` (`VARIANTS=...`).

## Rules files (`salve/rules/{planner,reader,writer,reviewer}.md`, appended to the role's prompt)
- In: `failures --label <dev label>` shows the failure on at least 3 distinct dev questions (not runs) for that role
  and model. One line per rule, stating what to do; at most 3 rules per role (a fourth that qualifies replaces the
  one with the smallest dev effect).
- Every replay runs both arms, with and without the rule, on the same stored inputs and seeds; compare those two,
  never against the original failure count.
- Decided on dev: in when the targeted failure at least halves and no dev question gets worse; out when removing it
  leaves the dev count unchanged. When the model in a role changes, replay its rules on dev again or drop them.
- Held out runs once per version of a role's rules file, to confirm; its result is recorded whatever it is. Not
  worse means no question solved in all seeds now fails in all seeds, and mean quality is not below the no-rules row
  by more than the seed spread. If it fails, drop the newest rule and record it; never tune against held out.
- Write each decision with its counts in the newest `docs/results/research-*.md`.

## The gate (`check`, deterministic)
Each `[n]` is a source; numbers with a unit or % are in the cited text or the question; cited preprints are called
preprints; cited papers are not retracted and match their Crossref title and year. Failures go back to the writer
(at most 2 rewrites); then the sentence loses its citation and is marked as the model's own knowledge.
