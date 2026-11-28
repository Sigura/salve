"""Calibration text for llama-imatrix: the served model answers quant/calib_questions.jsonl under the medic system
prompt, and llama-server's /apply-template renders each exchange in the model's own chat format.

usage: python -I quant/make_calib.py --url http://127.0.0.1:8087 --out work/quant/calib-LABEL.txt
       [--sampling JSON] [--max-tokens 1024] [--skip N] [--limit N]
imatrix uses --limit 150; the KLD text uses --skip 150, so the two never share a question.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval"))
from llm import Chat  # noqa: E402

SYSTEM_PROMPT = (HERE.parent / "medic" / "prompt.md").read_text().strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="llama-server base URL, without /v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--questions", default=str(HERE / "calib_questions.jsonl"))
    ap.add_argument("--sampling", default='{"temperature":0.7,"top_p":0.95}')
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    base = args.url.rstrip("/")
    chat = Chat(f"{base}/v1")
    sampling = json.loads(args.sampling)
    rows = [json.loads(line) for line in open(args.questions) if line.strip()][args.skip:][: args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    chunks, truncated = [], 0
    for i, row in enumerate(rows):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": row["text"]}]
        r = chat.complete(msgs, max_tokens=args.max_tokens, seed=args.skip + i, **sampling)
        truncated += r["finish_reason"] == "length"
        t = chat.client.post(f"{base}/apply-template", json={"messages": msgs + [{"role": "assistant", "content": r["content"]}]})
        t.raise_for_status()
        chunks.append(t.json()["prompt"])
        print(f"[{i + 1}/{len(rows)}] {row['id']} {len(r['content'])} chars {r['finish_reason']}", flush=True)
    out.write_text("\n\n".join(chunks))
    print(f"{out}: {len(chunks)} exchanges, {sum(map(len, chunks))} chars, {truncated} cut at max tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
