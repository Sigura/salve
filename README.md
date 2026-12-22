# salve

A local medical assistant ("salve"): one medical LLM served by llama-server on its own GPU, a thin HTTP service in
front of it with a chat page, and the eval and quantisation tooling used to choose and build that model. It answers
in English. It is reached from the Telegram bot as `/dr` (a patch for ml2claude-devbox in `patches/`).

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
Docker until stopped, also after a reboot. Run it from the repo folder: devbox ties the service to that folder, and
the command uses relative paths. `--port 8766` puts the chat page on the host's `127.0.0.1:8766`; the server must then
listen on `0.0.0.0` in the container, which needs a token (`.devbox/` is git-ignored). The Telegram bot needs no port.
`--llm local` lets the container reach the stack's model servers at `llm-local`. The doctor gets GPUs 1 and 3
(`--gpus device=1,3`) and starts on the one with more free memory (`SERVE_DEV=auto`, see scripts/serve.sh); GPUs in
coord/resources.md.

```bash
cd ~/salve
openssl rand -hex 24 > .devbox/salve-token   # once
devbox serve salve --port 8766 --llm local --gpus device=1,3 -- bash -c 'SERVE_DEV=auto SERVE_MTP=1 scripts/serve.sh models/local/Reasoning-Medical-27B/27c875dd14ac20e977bdb9a0ef49ba96cdfce935/Reasoning-Medical-27B-Q5_K_M-imat.gguf &
  exec env SALVE_MODEL_URL=http://127.0.0.1:8087/v1 SALVE_HOST=0.0.0.0 SALVE_TOKEN_FILE=.devbox/salve-token python -m salve.server'
devbox serve logs -f salve        # its log
devbox serve restart salve        # after a code change; a changed command or port: devbox serve stop salve, then serve again
```

The page then opens at `http://127.0.0.1:8766/?token=<the token>`. Without `--port` and the two `SALVE_HOST`/
`SALVE_TOKEN_FILE` settings, only the bot and the container itself reach the service.

The Telegram bot starts with salve-server when `TG_BOT_TOKEN` and `SALVE_TG_USERS` are set (environment or `.env`):
[docs/telegram.md](docs/telegram.md).

## Docs

| file | what |
|---|---|
| [docs/usage.md](docs/usage.md) | usage examples, in the page, the bot and over HTTP |
| [docs/api.md](docs/api.md) | the HTTP endpoints: `/consult` (with `role`), `/consilium`, `/research`, `/forget` |
| [docs/telegram.md](docs/telegram.md) | the bot: access, topics as projects, answers, commands |
| [docs/eval.md](docs/eval.md) | choosing and building the model: evals, research eval, setup, own quants |
| [docs/doctor-model.md](docs/doctor-model.md) | the model choice: every measurement and decision, with its expectation |
| [docs/results/research-scores.md](docs/results/research-scores.md) | research loop: scores against expectations, and the results files by date |
| [docs/research-plan.md](docs/research-plan.md) | the research loop's plan and status |
| [docs/interim-results.md](docs/interim-results.md) | test results in plain words |
