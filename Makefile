.PHONY: install test run eval report serve download setup status

install:
	pip install -e '.[dev,quant]'

# everything salve needs (scripts/setup.sh): fetch and build what is missing, then a status row per piece
setup:
	scripts/setup.sh

status:
	scripts/setup.sh --check

test:
	python -m pytest -q

run:
	salve-server

# M=path/to/model.gguf [PORT=8087] [CTX=16384] [MTP=0 for a GGUF without an MTP layer]
MTP ?= 1
serve:
	SERVE_MTP=$(MTP) scripts/serve.sh $(M) $(PORT) $(CTX)

# L=label URL=http://127.0.0.1:8087/v1 JUDGE=http://llm-local:8080/v1 JUDGE_KEY=~/llm_coder/llm/secrets/deepseek-v4.1-flash-1017.key
eval:
	for t in knowledge answers frankness triage speed; do \
	  python -I eval/run_eval.py $$t --label $(L) --url $(URL) --judge-url $(JUDGE) --judge-key-file $(JUDGE_KEY) $(EVAL_ARGS) || exit 1; \
	done

report:
	python -I eval/report.py

download:
	python -I scripts/download.py --list
