---
name: research-loop
description: Continue salve's research-loop work (the open research PR, #20 since 2026-12-11) in a fresh session - load the state from the repo, check the runs, send the 30-minute Telegram reports, write up finished rows against their expectations. Use when the user says /research-loop, "continue the research loop", or pastes an old research handoff.
---

# salve research loop

The state lives in files, not in a handoff prompt. Read, in this order, and nothing else up front:
1. `salve/AGENTS.md` (standing rules: expectation before each batch, held out never shapes anything, local models only).
2. `docs/research-plan.md` (the plan and order).
3. `docs/results/research-scores.md` (the scores table, every row against its expectation, and the index of the
   results files) and, of the newest results file (the index's last row), its `##` headings and its last 3 sections
   (the pending expectations and latest results). Any other section only when a decision or an unchecked PR item
   needs it, by its heading (`grep -n '^## ' docs/results/*.md`).
4. The open research PR (#20; #9, #10 and #12 are merged), `mcp__devbox-gh__pr_status 20`: its `## Next` and unchecked
   `## Changes` items are the to-do list.

Read 1-3 and run `scripts/research_status.sh` in one Bash call, in parallel with 4 and `mcp__devbox-jobs__serve_list`:
```
cd /home/sigura/salve/.claude/worktrees/research-split; d=$(ls docs/results/research-2*.md | tail -1)
echo "--- AGENTS"; cat salve/AGENTS.md; echo "--- plan"; cat docs/research-plan.md
echo "--- scores"; cat docs/results/research-scores.md
echo "--- headings of $d"; grep -n '^## ' $d
echo "--- last 3"; tail -n +$(grep -n '^## ' $d | tail -3 | head -1 | cut -d: -f1) $d
echo "--- status"; scripts/research_status.sh
```
(a bare `====` separator is a zsh parse error). Keep the scores section current: a row's result goes into it when
its own section is written. Start from the PR's `## Next`. Report to the user in a few lines: what
finished since the PR was last updated, what runs, what is on them.

## Working rules
- Worktree `.claude/worktrees/research-split`, branch `claude/research-split`, one open PR (#20); commit there, push with `mcp__devbox-gh__push`. After each finished
  piece: write it in the newest `docs/results/research-*.md` against its expectation, commit, push, then re-fetch the
  PR body and update its checklist with `mcp__devbox-gh__update_pr`.
- Write the expectation in the newest `docs/results/research-*.md` and commit it before any run or replay it is for.
- A results file past ~900 lines: start `docs/results/research-<date>.md` with the next section and add its row to
  the index in `research-scores.md`.
- In the worktree, `salve` imports from the main checkout unless `PYTHONPATH=src` is set: run tests and eval commands
  with it (`PYTHONPATH=src python -m pytest -q`).
- New devbox services are the user's to start: give the exact `devbox serve ...` command. Commands that worked are in
  the doc and the PR; `scripts/research_eval.sh` lists its env switches (LABEL, SPLIT, GATE, JUDGE, RULES,
  NO_RESEARCH, REVIEWER_ID, SERVE_DEV). GPU 1 is the doctor's; GPU 0 runs the judge; GPU 3 is the research card.
- The judge (deepseek-v4.1-flash) is only reachable from `--llm` services, not from this shell. Judge verdicts are
  cached per label (`scores.jsonl`, `gate_support.jsonl`), so reruns without the judge work once they are filled.
- Europe PMC fails on bursts (500/503, timeouts): `research.get` retries; do not add other workarounds.

## While runs are going
- Every 30 minutes (CronCreate, minutes 7 and 37) run `scripts/research_status.sh`, add `serve_list` only when a
  service looks stuck or finished, and send one short Telegram reply to chat 414577394: progress and ETA per job,
  intermediate results so far (counts and scores already available, against the expectation), judge health, "On you: <exact command>" or "Nothing on you". Stop the cron when nothing runs.
- Watch for ends with one background `until grep -qE '== done|== failed' <log>; do sleep 30; done` per job, not a
  Monitor on `tail -F` (it expires every 30 minutes and missed an end once).
- Long reads (traces, logs, judge outputs, many files) go to the `researcher` agent with a question that wants
  numbers back; keep raw dumps out of this session. Write-ups and commits stay here.

## End of a batch
- Before sending the owner a plain-words summary, check it against the result section line by line: every claim has
  its number, split, n and held-out status; no claim is stronger than the section's own wording.
- Once per PR, list in its body which root CLAUDE.md rules the batch used and which were broken; a rule not needed in
  three batches is a candidate to drop.

## Measuring whether this setup helps
At each handoff (end of a session), add one line to the open research PR's body under `## Workflow check`:
`<date> | session start: tool calls until the first useful action | 30-min report: tool calls, approx. KB of tool
output | missed events | handoff lost: yes/no`. The baseline is the session of 2026-12-01/02 (see that section).
