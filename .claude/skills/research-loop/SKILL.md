---
name: research-loop
description: Continue salve's research-loop work (PR #9) in a fresh session - load the state from the repo, check the runs, send the 30-minute Telegram reports, write up finished rows against their expectations. Use when the user says /research-loop, "continue the research loop", or pastes an old research handoff.
---

# salve research loop

The state lives in files, not in a handoff prompt. Read, in this order, and nothing else up front:
1. `salve/AGENTS.md` (standing rules: expectation before each batch, held out never shapes anything, local models only).
2. `docs/research-plan.md` (the plan and order).
3. `docs/doctor-model.md` from the heading `## Research loop: baseline result` to the end: every expectation and
   result so far. The last sections say what is pending.
4. PR #9 (`mcp__devbox-gh__pr_status 9`): its `## Changes` list is the to-do list; unchecked items are open.

Read 1-3 and run `scripts/research_status.sh` in one Bash call, in parallel with 4 and `mcp__devbox-jobs__serve_list`;
separate the files with `echo "--- name"` (a bare `====` is a zsh parse error). Start from the PR's `## Next`. Report to the user in a few lines: what
finished since the PR was last updated, what runs, what is on them.

## Working rules
- Branch `claude/research-ranking`, one PR (#9); commit there, push with `mcp__devbox-gh__push`. After each finished
  piece: write it in `docs/doctor-model.md` against its expectation, commit, push, then re-fetch the PR body and
  update its checklist with `mcp__devbox-gh__update_pr`.
- Write the expectation in `docs/doctor-model.md` and commit it before any run or replay it is for.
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

## Measuring whether this setup helps
At each handoff (end of a session), add one line to the PR #9 body under `## Workflow check`:
`<date> | session start: tool calls until the first useful action | 30-min report: tool calls, approx. KB of tool
output | missed events | handoff lost: yes/no`. The baseline is the session of 2026-12-01/02 (see that section).
