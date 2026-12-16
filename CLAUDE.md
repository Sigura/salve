# Rules for agents in this repo

Drawn from salve's results; sources in brackets (sections of docs/results/research-*.md, index in
research-scores.md). Research loop: salve/AGENTS.md.

## Runs and changes

1. Write the expected result in the newest docs/results/research-*.md and commit it before any run or replay.
   (salve/AGENTS.md)
2. Held out runs once per version and never shapes a rule; failures are counted on dev only. (Dev +0.089 for
   deepseek writing became +0.011 on held out: held-out writer check)
3. A same-seed replay is not a second sample (84 of 90 writer answers identical): use `--seed-offset`. (noise floor)
4. Retrieval limits answers (fact right 0.83 with the reference kept, 0.38 without): search side first. (citation hop)
5. Fact right decides; quality carries a caveat: no support judge passes on 125 hand labels. (four support judges)
6. Two judges, when a choice depends on the judge: deepseek and Qwen3.8 differ by 0.12-0.20 on the same answers,
   and once in sign. (each alone on dev; held-out writer check)
7. A tool decides, not a reading: tests (`python -m pytest -q`) and `bash -n` before calling a change done.
8. A default in the app (server.py, serve scripts) changes in the commit that records its result passing its bar,
   never before; an untested switch stays opt-in.

## Reporting numbers

9. Recount from the result files (`eval/research_eval.py report`), then write. A result section ends with one line:
   labels, the command that recounts it, where the traces live and how long they are kept.
10. Per-seed values next to every mean. Every result in an owner summary carries its split and, for dev, its held-out
    status: confirmed, not reproduced or not run. (Dev +0.089 was called "a real gain" after held out gave +0.011)
11. Two uncertainties, apart: run noise (A/A discordance, by question first, then runs; a floor is named by the steps
    it repeated and used only for arms that vary them) and question sampling (bootstrap interval). An effect exceeds
    both; low run noise does not narrow the interval. Else "within noise". (noise floor)
12. A zero or small count carries n and the rate it still allows (~3/n): "0 of 26, true rate up to ~10%"; no "safe"
    or "never" from a count. Say what was not measured as plainly as what was.
13. A question whose verdict flips on an identical answer, or that a judge reads both ways, goes into
    eval/data/research_watch.jsonl (id, date, why); `report` prints results with and without it.
14. Name what else differs between arms (card, day, server load, judge, code). A reversed finding: fix every doc.

## Tried, no gain

Planner rules A/B/C, writer rules for numbers and overclaims, keep 12, more hits per query, link-count citation hop,
deepseek as reader and as writer, draft mode, a second planning round (r2 − r1 −0.011 found, 2 questions lost, +37 s),
the reviewer (balanced accuracy 0.500) and reviewer only on failure, four support judges, thinking for a checking
role, token confidence as a flag or a hint (llm_coder AUC 0.55), more prompt rules for the doctor as planner or
writer. Reopen only with a new idea.

From llm_coder's loop experiments, Dec 13-15 (DeepSeek writing code against hidden tests; `docs/rounds-study.md`
C1-C5 and D1-D3, `docs/prompt-repeat.md`, commit cefdad3), none beyond its noise: more than four rounds (rounds 5-6
solved 1 of 5 unsolved, +6% minutes per solve), a fresh start after failed rounds, naming what got worse (the
regressed tests), the prompt sent twice (8 of 24 against controls 5 and 6; short prompts 14 against 16 of 25),
stopping at a repeated failure (would have cut 11 later solves to save 4% of rounds), a model-made check in place of
a real one (probe output 6 against test output 19 of 24, and it broke passing files).

## Owner's rules

- Don't switch the owner's working branch; research work goes in a worktree and one open PR.
- GPU 1 is the doctor's. GPU and RAM: coord/resources.md (ours), ~/llm_coder/coord/requests.md (theirs).
- New devbox services are the owner's to start: give the exact `devbox serve` command. Don't edit a script a
  running service executes.
- Loop roles run on local models; only hosts in salve/hosts.txt; real conversations never go to disk.
- App data as files and folders, not databases. English only. Plain English, short sentences.
- The best-measured arm becomes the default; the owner accepts slower answers.
