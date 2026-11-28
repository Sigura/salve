# salve

A local medical assistant ("medic"): one medical LLM served by llama-server on its own GPU, a thin HTTP service in
front of it with a chat page, and the eval and quantisation tooling used to choose and build that model. It answers
in English. It is reached from the Telegram bot as `/dr` (a patch for ml2claude-devbox in `patches/`).

Which model, which quant and why, with every measurement: [docs/doctor-model.md](docs/doctor-model.md).

## Layout

| path | what |
|---|---|
| `src/medic/` | the service: consultation pipeline (system prompt, per-conversation history with a TTL, thinking stripped) and the HTTP/SSE server with its chat page |
| `medic/prompt.md` | the system prompt, used by the service, the eval and the calibration text |
| `eval/` | eval harness: MedQA knowledge, judged answers, frankness, triage, fixed clinical cases, speed; `eval/report.py` prints the tables |
| `quant/` | calibration questions, calibration text builder, imatrix quants, KL divergence against bf16 |
| `scripts/` | pinned downloads, `serve.sh` (llama-server with the stack's flags), `eval_candidate.sh`, MeditronFO conversion |
| `patches/` | changes for the read-only repos (ml2claude-devbox `/dr`) |
| `systemd/`, `install.sh` | the service as a systemd user unit |

## Run

```bash
make install                      # pip install -e '.[dev,quant]'
make test
scripts/serve.sh MODEL.gguf      # llama-server on 127.0.0.1:8087, GPU 1, alias "doctor"
make run                          # medic-server on 127.0.0.1:8766: chat page at /, POST /consult, POST /forget
./install.sh                      # or as a systemd user unit; settings in ~/.config/medic/env
```

`POST /consult` takes `{"conversation": "<id>", "text": "...", "stream": false}` and returns the answer; with
`"stream": true` it sends server-sent events. `POST /forget` with `{"conversation": "<id>"}` drops a conversation.
Settings are `MEDIC_*` environment variables (listed at the top of `src/medic/server.py`); a non-loopback
`MEDIC_HOST` requires `MEDIC_TOKEN_FILE`.

## Choosing and building the model

```bash
scripts/download_all.sh -j 3                         # files in scripts/downloads.txt, pins in docs/hf-pins.json
scripts/eval_candidate.sh MODEL.gguf LABEL           # cases, knowledge, speed on GPU 1
JUDGE_URL=http://llm-local:8080/v1 JUDGE_KEY_FILE=... \
  scripts/eval_candidate.sh MODEL.gguf LABEL "answers frankness triage"
python -I eval/report.py                             # tables; --show LABEL.answers prints judgements
```

Own quants: `scripts/convert_meditron.sh` (safetensors to bf16 GGUF to Q4_K_M), `quant/make_calib.py` (answers to
the calibration questions, rendered with the model's chat template), `quant/imatrix_quant.sh` and `quant/kld.sh`
(mean and p99 KL divergence against bf16 on held-out answers).
