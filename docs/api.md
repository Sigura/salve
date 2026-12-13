# HTTP API

salve-server listens on `127.0.0.1:8766` (`make run`). Settings are `SALVE_*` environment variables, listed at the
top of `src/salve/server.py`; a non-loopback `SALVE_HOST` requires `SALVE_TOKEN_FILE`. Examples with curl:
[usage.md](usage.md).

## `POST /consult`

`{"conversation": "<id>", "text": "...", "stream": false}` returns the answer; `"stream": true` sends server-sent
events.

- `"role"` (optional) names a consultation stance, a file in `salve/roles/` (`evidence`, `practice`,
  `conservative`; a new file is a new stance). The facts and safety rules stay the same; the decision rule changes:
  what counts as an indication, the evidence bar, the risk posture. It goes into the system prompt of the prose
  answer only; without it the prompt is `salve/prompt.md` alone. An unknown role is a 400 that lists the valid ones.
- Every consult first runs a short structured pass (a JSON differential with the separating question and an
  emergency flag), then the doctor's scoring pass (the candidates as lettered options, the answer letter's
  probability, averaged over rotated orders). The prose answer is written from that differential.
- Percentages are shown only when `salve/calibration.json` exists (`eval/ddx_eval.py export-calibration`).
- The stream carries `trace` events (`sample`, `merge`, `score`, `vote`) and one `ddx` event before the answer.

## `POST /consilium`

As `/consult`, plus the panel: every model in `SALVE_PANEL` that is loaded right now gives its differential and
scores the merged options; the answer says who voted. An emergency raised by any model leads the answer. Panel member
names must match the eval labels in the calibration file.

## `POST /research`

`{"text": "..."}` answers from the literature, as server-sent events:

| event | what |
|---|---|
| `plan` | term queries for Europe PMC, plus a `label` query per drug named |
| `search_failed` | a query whose search failed; the rest go on |
| `hits` | at most 8 sources, with year, type, preprint and retraction flags |
| `note` / `skipped` | per source: read on the open-access full text when there is one, else the abstract; for a drug, its newest US label's dosage section (openFDA); retracted papers are skipped |
| `answer` | text with `[n]` citations and the sources listed |

- Each main, harms and review query is searched twice: Europe PMC's default ranking, and title and abstract sorted
  by citations, so classic trials come back. A citation hop adds 2 papers picked from the kept papers' references.
- Only the search terms leave the machine. Hosts the research code may call: `salve/hosts.txt`.
- The gate (`gate` events: citations, numbers, preprints and Crossref records checked) is opt-in. The reviewer
  (`review` event) is closed: balanced accuracy 0.500 on 125 hand-labelled sentences.
- Plan: [research-plan.md](research-plan.md); working rules and rules files: `salve/AGENTS.md`.

## `POST /forget`

`{"conversation": "<id>"}` drops a conversation.

## While the model loads

When the model server is asleep or loading (llama-server's 503 "Loading model" after `SERVE_SLEEP_SEC` idle), every
endpoint waits for it, up to `SALVE_LOAD_TIMEOUT_SEC` (600), and streams `{"loading": {"seconds", "expected"}}`
events meanwhile; `expected` is how long the previous load took.
