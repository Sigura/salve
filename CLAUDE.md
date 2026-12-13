# Rules for agents in this repo

Drawn from salve's results; sources in brackets (sections of docs/doctor-model.md). Research loop: salve/AGENTS.md.

## Runs and changes

1. Write the expected result in docs/doctor-model.md and commit it before any run or replay. (salve/AGENTS.md)
2. Held out runs once per version and never shapes a rule; failures are counted on dev only. (Dev +0.089 for
   deepseek writing became +0.011 on held out: held-out writer check)
3. A same-seed replay is not a second sample: 84 of 90 writer answers came back identical. Use `--seed-offset`
   for a control. (noise floor)
4. Retrieval limits the answers: fact right 0.83 where the reference is kept, 0.38 where not. Work on the search
   side first. (citation hop, full dev row)
5. Fact right decides; quality carries a caveat: no support judge passes on 125 hand labels. (four support judges)
6. Two judges, when a choice depends on the judge: deepseek and Qwen3.8 differ by 0.12-0.20 on the same answers,
   and once in sign. (each alone on dev; held-out writer check)
7. A tool decides, not a reading: tests (`python -m pytest -q`) and `bash -n` before calling a change done.

## Reporting numbers

8. Recount from the result files (`eval/research_eval.py report`), then write.
9. Per-seed values next to every mean; mark single seeds and samples.
10. An effect exceeds the A/A discordance and its interval excludes 0; else write "within noise". (noise floor)
11. Name what else differs between arms: card, day, server flags and load, judge server and its restarts, code.
12. If a result reverses a finding, fix every doc that states it and list them in the report.

## Tried, no gain

Planner rules A/B/C, writer rules for numbers and overclaims, keep 12, more hits per query, link-count citation hop,
deepseek as reader and as writer, draft mode, the reviewer (balanced accuracy 0.500) and reviewer only on failure,
four support judges, thinking for a checking role, token confidence as a flag or a hint (llm_coder AUC 0.55),
more prompt rules for the doctor as planner or writer. Reopen only with a new idea.

## Owner's rules

- Don't switch the owner's working branch; research work goes in a worktree and one open PR.
- GPU 1 is the doctor's. GPU and RAM: coord/resources.md (ours), ~/llm_coder/coord/requests.md (theirs).
- New devbox services are the owner's to start: give the exact `devbox serve` command. Don't edit a script a
  running service executes.
- Loop roles run on local models; only hosts in salve/hosts.txt; real conversations never go to disk.
- App data as files and folders, not databases. English only. Plain English, short sentences.
- The best-measured arm becomes the default; the owner accepts slower answers.
