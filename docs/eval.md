# Choosing and building the model

Every measurement and decision: [doctor-model.md](doctor-model.md) (model choice), [results/research-scores.md](results/research-scores.md) (research loop). Research loop: [research-plan.md](research-plan.md), rules in `salve/AGENTS.md`.

## Candidates

```bash
scripts/download_all.sh -j 3                         # files in scripts/downloads.txt, pins in docs/hf-pins.json
scripts/eval_candidate.sh MODEL.gguf LABEL           # cases, knowledge, speed on GPU 1
JUDGE_URL=http://llm-local:8080/v1 JUDGE_KEY_FILE=... \
  scripts/eval_candidate.sh MODEL.gguf LABEL "answers frankness triage"
python -I eval/report.py                             # tables; --show LABEL.answers prints judgements
```

## Confidence methods

On the diagnosis set (`eval/data/diagnosis.jsonl`, calibration and test halves):

```bash
EVAL_ARGS="--workers 4" scripts/eval_candidate.sh MODEL.gguf LABEL ddx --parallel 4   # passes, merges, scoring
python -I eval/ddx_eval.py report LABEL                     # single, repeats, surest try, scoring rows
python -I eval/ddx_eval.py panel-pool --pool P --members L1 L2 --merge-label L1   # then panel-score per member
python -I eval/ddx_eval.py panel-report P; python -I eval/ddx_eval.py ladder --doctor L1 --pool P
python -I eval/ddx_eval.py export-calibration L1 --pool P   # writes salve/calibration.json for the service
```

## Research answers

On `eval/data/research.jsonl` (90 questions, 30 per kind: treatment and dosing, diagnosis and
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

## Setup and own quants

`make setup` on a fresh machine downloads every file in `scripts/downloads.txt` (~300 GB), clones llama.cpp at the
engine's build into `work/llama.cpp-src`, builds `work/convert-venv` and `work/tf5`, converts MeditronFO and
Reasoning-Medical, serves the downloaded Reasoning-Medical Q4_K_M on :8090 for the calibration text and builds the
imatrix quants, the doctor's Q5_K_M among them (GPU: `SERVE_DEV` / `DEV`, default the one with the most free memory if 20 GB are free). The llama.cpp engine (from
llm_coder) and the running services are only reported. A service in another devbox container gives no reply to the
dev container (`silent`): run `make status` on the host for those rows.

Own quants: `scripts/convert_meditron.sh` (safetensors to bf16 GGUF to Q4_K_M), `quant/make_calib.py` (answers to
the calibration questions, rendered with the model's chat template), `quant/imatrix_quant.sh` and `quant/kld.sh`
(mean and p99 KL divergence against bf16 on held-out answers).
