# salve

A local medical assistant ("salve"): one medical LLM served by llama-server on its own GPU, a thin HTTP service in
front of it with a chat page, and the eval and quantisation tooling used to choose and build that model. It answers
in English. It is reached from the Telegram bot as `/dr` (a patch for ml2claude-devbox in `patches/`).

Which model, which quant and why, with every measurement: [docs/doctor-model.md](docs/doctor-model.md).

## Layout

| path | what |
|---|---|
| `src/salve/` | the service: consultation pipeline (system prompt, per-conversation history with a TTL, thinking stripped) and the HTTP/SSE server with its chat page |
| `salve/prompt.md` | the system prompt, used by the service, the eval and the calibration text |
| `eval/` | eval harness: MedQA knowledge, judged answers, frankness, triage, fixed clinical cases, speed; `eval/report.py` prints the tables |
| `quant/` | calibration questions, calibration text builder, imatrix quants, KL divergence against bf16 |
| `scripts/` | `setup.sh` (`make setup` / `make status`), pinned downloads, `serve.sh` (llama-server with the stack's flags), `eval_candidate.sh`, MeditronFO conversion |
| `patches/` | changes for the read-only repos (ml2claude-devbox `/dr`) |
| `systemd/`, `install.sh` | the service as a systemd user unit |

## Run

```bash
make status                       # one row per piece salve needs (package, engine, weights, toolchain, quants, services)
make setup                        # the same, fetching and building what is missing first; logs in work/setup/
make install                      # only the package: pip install -e '.[dev,quant]'
make test
scripts/serve.sh MODEL.gguf      # llama-server on 127.0.0.1:8087, GPU 1, alias "doctor"
make run                          # salve-server on 127.0.0.1:8766: chat page at /, POST /consult, /consilium, /research, /forget
./install.sh                      # or as a systemd user unit; settings in ~/.config/salve/env
```

Inside devbox, on the host, as one service: the model server and salve-server in one container, restarted by
Docker until stopped. `--port 8766` puts the chat page on the host's `127.0.0.1:8766`; the server must then listen on
`0.0.0.0` in the container, which needs a token (`.devbox/` is git-ignored). The Telegram bot needs no port.

```bash
openssl rand -hex 24 > .devbox/salve-token
devbox serve salve --port 8766 -- bash -c 'SERVE_DEV=CUDA1 SERVE_MTP=1 scripts/serve.sh MODEL.gguf &
  exec env SALVE_MODEL_URL=http://127.0.0.1:8087/v1 SALVE_HOST=0.0.0.0 SALVE_TOKEN_FILE=.devbox/salve-token python -m salve.server'
devbox serve logs -f salve        # its log
devbox serve restart salve        # after a code change; a changed command or port: devbox serve stop salve, then serve again
```

The page then opens at `http://127.0.0.1:8766/?token=<the token>`. Without `--port` and the two `SALVE_HOST`/
`SALVE_TOKEN_FILE` settings, only the bot and the container itself reach the service.

`POST /consult` takes `{"conversation": "<id>", "text": "...", "stream": false}` and returns the answer; with
`"stream": true` it sends server-sent events. An optional `"role"` names a consultation stance, a file of
`salve/roles/` (`evidence`, `practice`, `conservative`; a new file is a new stance): the same facts and safety rules,
a different decision rule (what counts as an indication, the evidence bar, the risk posture). It is added to the
system prompt of the prose answer only; without it the prompt is `salve/prompt.md` alone. An unknown role is a 400
that lists the valid ones. `POST /forget` with `{"conversation": "<id>"}` drops a conversation.
Every consult first runs a short structured pass (a JSON differential with the separating question and an
emergency flag) and the doctor's scoring pass (the candidates as lettered options, the answer letter's probability,
averaged over rotated orders); the prose answer is then written from that differential. `POST /consilium` adds the
panel: every model in `SALVE_PANEL` that is loaded right now gives its differential and scores the merged options,
and the answer says who voted. An emergency raised by any model leads the answer. Percentages are shown only when
`salve/calibration.json` exists (`eval/ddx_eval.py export-calibration`); the stream carries `trace` events
(`sample`, `merge`, `score`, `vote`) and one `ddx` event before the answer. Panel member names must match the eval
labels in the calibration file.

When the model server is asleep or loading (llama-server's 503 "Loading model" after `SERVE_SLEEP_SEC` idle), every
endpoint waits for it, for up to `SALVE_LOAD_TIMEOUT_SEC` (600), and streams `{"loading": {"seconds", "expected"}}`
events meanwhile; `expected` is how long the previous load took.

`POST /research` takes `{"text": "..."}` and answers from the literature, as server-sent events: `plan` (term
queries for Europe PMC, plus a `label` query per drug named), `search_failed` (a query whose search failed; the rest
go on), `hits` (at most 8 sources, with year, type, preprint and retraction flags), a `note` or `skipped` per source
(read on the open-access full text when there is one, else the abstract; for a drug, its newest US label's dosage
section from openFDA; retracted papers are skipped), then `answer` (text with `[n]` citations and the sources
listed). Each main, harms and review query is searched twice: Europe PMC's default ranking and, on title and
abstract, sorted by citations, so classic trials come back. Only the search terms leave the machine. Hosts the
research code may call are in `salve/hosts.txt`. Off until their eval rows pay: the gate (`gate` events: citations,
numbers, preprints and Crossref records checked, failures rewritten or stripped of their citation) and a reviewer
(another local model; `review` event). The plan is `docs/research-plan.md`; working rules, rules files and how a
rule gets in are in `salve/AGENTS.md`.

Settings are `SALVE_*` environment variables (listed at the top of `src/salve/server.py`); a non-loopback
`SALVE_HOST` requires `SALVE_TOKEN_FILE`.

## Usage examples

The same examples are on the chat page's start screen (a click puts one in the box) and in the bot's `/start`,
`/help` and `/clear` replies (`src/salve/examples.py`). Each states age, the problem, since when and what the
person takes, as the doctor asks; follow-ups stay in the same chat.

1. **A case, then follow-ups in the same chat.** Ask:
   > 58-year-old man, type 2 diabetes on metformin 1 g twice daily and lisinopril 20 mg. eGFR fell from 62 to 41 over a year, HbA1c 7.4%. Should anything change?

   then, when a result comes in:
   > Potassium came back 5.6 mmol/L. What now, and when to recheck?

   The second answer keeps the first in view (the metformin dose for that eGFR, the ACE inhibitor and the potassium).
2. **A work-up: differential and the test that separates it.**
   > 34-year-old woman: 3 weeks of palpitations, fine tremor, 4 kg weight loss and a tender neck after a cold. TSH < 0.01, free T4 high. Likely causes, and which test tells them apart?

   On the page, "Differential" above the answer shows the candidates, their scores and the separating question.
3. **Second opinions from the panel (consilium).** Turn on ⚖ Consilium on the page, or in Telegram:
   > /consilium 72-year-old with atrial fibrillation, not anticoagulated: sudden painless loss of vision in the right eye 2 hours ago. What is it and what should happen now?

   Every loaded panel model gives its differential; the answer says who voted, and an emergency raised by any model
   leads it.
4. **A patient's own project with their documents.** In Telegram, `/project Mom - cardiology` in General opens a
   topic for it; on the page, pick or make the project and add her discharge letter with 📎. Then, in that topic or
   project:
   > Going by her discharge letter, which of her drugs interact with clarithromycin, and what could be used instead?

   Her documents go into every chat of the project; `/resume` lists its earlier chats and `/resume N` continues one.
5. **The same facts under another stance.** In Telegram, `/role evidence` (or pick it on the stance buttons), then:
   > 46-year-old woman, healthy, non-smoker: LDL 3.1 mmol/L, triglycerides 1.4 mmol/L, blood pressure 122/78. Should I take omega-3 fish oil to protect my heart?

   Then 🔀 Other view → practice under the answer: the same question answered under that stance, as a reply, without
   changing the topic's stance or the saved chat. Each answer ends with the stance it used and says when its
   recommendation follows from the stance rather than from the facts. Over HTTP it is `"role": "evidence"`.

Over HTTP, the first example with its follow-up:

```bash
curl -s localhost:8766/consult -H 'Content-Type: application/json' \
  -d '{"conversation": "dad", "text": "58-year-old man, type 2 diabetes on metformin 1 g twice daily and lisinopril 20 mg. eGFR fell from 62 to 41 over a year, HbA1c 7.4%. Should anything change?"}'
curl -s localhost:8766/consult -H 'Content-Type: application/json' \
  -d '{"conversation": "dad", "text": "Potassium came back 5.6 mmol/L. What now, and when to recheck?"}'
curl -s localhost:8766/forget -H 'Content-Type: application/json' -d '{"conversation": "dad"}'
curl -s localhost:8766/consult -H 'Content-Type: application/json' \
  -d '{"conversation": "fish", "role": "evidence", "text": "46-year-old woman, healthy, non-smoker: LDL 3.1 mmol/L, triglycerides 1.4 mmol/L, blood pressure 122/78. Should I take omega-3 fish oil to protect my heart?"}'
```

## Telegram bot

With `TG_BOT_TOKEN` set (environment or the repo's `.env`), salve-server also long-polls a Telegram bot. Only the
user ids in `SALVE_TG_USERS` (comma-separated, also read from `.env`) are answered; anyone else is told their id,
so adding a person is one more id in that list and a restart. Every `/start` (allowed or not) is reported with the
sender's name, @username and id to `SALVE_TG_ADMIN` (default: the first id of `SALVE_TG_USERS`), in a "Users"
topic the bot opens in that chat. A report on someone not allowed carries ✅ Allow and ❌ Deny: Allow lets them in at
once and keeps them in `<data>/telegram.json` across restarts (only an allowed user in the admin's chat can press it).
`/users` in the admin's chat lists the users let in that way, with the day they were added and 🚫 Remove (those in
`SALVE_TG_USERS` stay). The person who sent `/start` is told their request went to the owner, and a repeated `/start`
is not reported again until the admin decides. Users let in with ✅ Allow use the bot only in their private chat with
it and see only the projects they made there (their messages outside topics go to their own `General <id>`); users in
`SALVE_TG_USERS` see every project, as before.

Topics are projects, as in devbox's one topic per project. Turn on topics for the bot in @BotFather: `/mybots`, the
bot, Bot Settings, Threaded Mode, Turn on. Then in the bot's chat:

- A topic is the chat page's project of the same name, made when there is none. Its documents (added on the page)
  go into the context, and its chats are saved under `SALVE_DATA_DIR`: they survive restarts, show on the page
  and are searchable. `<data>/telegram.json` keeps which project and chat each topic is on.
- Messages outside topics (General, or a chat without Threaded Mode) go to the `general` project.
- One topic per patient or subject (e.g. "Mom - cardiology") keeps their contexts apart.
- Answers are formatted: the model's Markdown (bold, italic, code, links, headings, lists) is sent as Telegram HTML,
  and as plain text when Telegram rejects it. While the model loads, the message shows a progress bar; the answer
  then comes as a new message, so the chat notifies.
- A question gets 👀 when it arrives and 👌 when it is answered; "typing…" stays on meanwhile. In a private chat the
  answer streams as a Telegram draft (`sendRichMessageDraft`) and is sent as a message when done; in a group it streams
  by edits of its message. Answers are rich messages, so Telegram renders their Markdown: headings, lists, tables.
- Under each answer: 🇷🇺 Русский (the doctor translates that message), 🔀 Other view (the same question answered
  under another stance, as a reply, outside the saved chat), 🗑 Remove (takes the exchange out of the saved chat and
  the context) and, on an answer cut at the length limit, ▶️ Continue (the doctor goes on from its end).
- A new topic, `/start` and `/new` show the topic's stance with a button per stance. An answer under a stance ends
  with a line naming it, and the stance is saved with the turn.
- Reply to a message, or quote part of it, to ask about exactly that: the quoted text goes in front of the question
  (plain questions and `/consilium`; not `/research` or `/polish`, which need a question that stands alone).
- 👍 or 👎 on an answer is saved as its `rating` in the chat file; taking the reaction back removes it.
- A `.md` or `.txt` file sent in a topic is added to that project's documents, as with ＋ on the page.
- Research answers are rich messages too, with their sources in a collapsed "Sources" block.
- The page's project panel links to the bot (`t.me/<bot>?start=<project>`): it posts in that project's topic, or
  opens one.
- A message mostly in Cyrillic (Russian) is translated by the doctor model first and shown in English with
  📋 Copy (Telegram's copy button, up to 256 characters; longer text copies by tapping it), ▶️ Run (asks the doctor
  with the English text, in the same topic) and ✖️ Close (deletes the preview). Previews live in memory: after a
  restart their buttons only say they expired.

| command | what |
|---|---|
| `/project NAME` | in General: open a new topic for project NAME (made if missing); in a topic: move the topic to it |
| `/project` | which project and chat this topic is on |
| `/new`, `/clear` | start a new chat in the topic's project; the old one stays saved |
| `/resume`, `/resume N` | list the project's last 10 chats; continue chat N of that list |
| `/consilium QUESTION` | answer with second opinions from the panel (`SALVE_PANEL`) |
| `/research QUESTION` | an answer from the medical literature (Europe PMC, openFDA) with its sources, as `POST /research`; takes minutes, not saved in the chat |
| `/polish QUESTION`, `/po` | the doctor rewrites the question for a clearer answer; then 📋 Copy, 🔬 Research, ▶️ Ask or ✖️ Close |
| `/role`, `/role NAME` | the topic's consultation stance (`evidence`, `practice`, `conservative`, `standard`; `practice` by default), with a button per stance; kept per topic in `telegram.json` |
| `/help`, `/start` | the same overview in the chat |

The bot sets this list as its command menu at start (`setMyCommands`, also in Russian, and with `/users` in the
admin's chat), so typing `/` shows the commands with their descriptions.

## Choosing and building the model

```bash
scripts/download_all.sh -j 3                         # files in scripts/downloads.txt, pins in docs/hf-pins.json
scripts/eval_candidate.sh MODEL.gguf LABEL           # cases, knowledge, speed on GPU 1
JUDGE_URL=http://llm-local:8080/v1 JUDGE_KEY_FILE=... \
  scripts/eval_candidate.sh MODEL.gguf LABEL "answers frankness triage"
python -I eval/report.py                             # tables; --show LABEL.answers prints judgements
```

Confidence methods on the diagnosis set (`eval/data/diagnosis.jsonl`, calibration and test halves):

```bash
EVAL_ARGS="--workers 4" scripts/eval_candidate.sh MODEL.gguf LABEL ddx --parallel 4   # passes, merges, scoring
python -I eval/ddx_eval.py report LABEL                     # single, repeats, surest try, scoring rows
python -I eval/ddx_eval.py panel-pool --pool P --members L1 L2 --merge-label L1   # then panel-score per member
python -I eval/ddx_eval.py panel-report P; python -I eval/ddx_eval.py ladder --doctor L1 --pool P
python -I eval/ddx_eval.py export-calibration L1 --pool P   # writes salve/calibration.json for the service
```

Research answers on `eval/data/research.jsonl` (90 questions, 30 per kind: treatment and dosing, diagnosis and
tests, risk and prognosis; `dev` 10 per kind for counting failures and writing rules, `heldout` 20 per kind for every
result row and never for a rule; each with its reference and the verbatim sentence holding the fact):

```bash
python -I eval/research_set.py check                     # every fact sentence still at its source (network)
devbox serve research-eval --llm local -- env SERVE_DEV=CUDA3 scripts/research_eval.sh   # serve, 3 seeds, score, report
#   env: LABEL, BASE, SPLIT, GATE=1, REVIEWER_ID=<provider server>, NO_RESEARCH=1 (control: plain chat answer), RULES=<rules folder>, KEEP=<sources kept, 8>, JUDGE=later (traces only) | only (score, report)
devbox serve research-replay --llm local -- env SERVE_DEV=CUDA3 SOURCE=L ARMS="A B" scripts/research_replay.sh  # replay arms on L's traces, score, report vs A
#   env: ROLE (writer), RULES, GATE=1, FACT_ONLY=1 (fact right only, one judge call per answer), JUDGE=later | only; an arm A:D takes drafts from the --no-research label D
python -I eval/research_eval.py run --label L --url URL --seeds 3 --split heldout        # traces in eval/results/research/L/
python -I eval/research_eval.py score --label L --judge-url URL                          # fact right, quality, reference found
python -I eval/research_eval.py report --label L --base B                                # paired per question, bootstrap interval
python -I eval/research_eval.py failures --label L                                       # failures per role, dev only
python -I eval/research_eval.py replay --role writer --source L --label N --url URL      # one role again on stored traces
#   run and replay also take --draft / --draft-from D (draft-first writer), --keep N, --gate, --rules DIR; score and report take --fact-only
python -I eval/research_eval.py gate --label L --judge-url URL                           # gate vs judge; reference answers
python -I eval/research_eval.py review --label L --reviewer-url U --judge-url URL        # reviewer's balanced accuracy
```

`make setup` on a fresh machine downloads every file in `scripts/downloads.txt` (~300 GB), clones llama.cpp at the
engine's build into `work/llama.cpp-src`, builds `work/convert-venv` and `work/tf5`, converts MeditronFO and
Reasoning-Medical, serves the downloaded Reasoning-Medical Q4_K_M on :8090 for the calibration text and builds the
imatrix quants, the doctor's Q5_K_M among them (GPU: `SERVE_DEV` / `DEV`, default the one with the most free memory if 20 GB are free). The llama.cpp engine (from
llm_coder) and the running services are only reported. A service in another devbox container gives no reply to the
dev container (`silent`): run `make status` on the host for those rows.

Own quants: `scripts/convert_meditron.sh` (safetensors to bf16 GGUF to Q4_K_M), `quant/make_calib.py` (answers to
the calibration questions, rendered with the model's chat template), `quant/imatrix_quant.sh` and `quant/kld.sh`
(mean and p99 KL divergence against bf16 on held-out answers).
