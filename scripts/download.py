#!/usr/bin/env python3
"""Download pinned GGUF files from Hugging Face into models/<repo>/<revision>/ and verify them.

Pins (revision sha, size, sha256) come from docs/hf-pins.json. Every verified file is appended to
models/versions.tsv as: repo  revision  file  size  sha256.

usage: scripts/download.py REPO FILE [FILE...]
       scripts/download.py --list
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PINS = ROOT / "docs" / "hf-pins.json"
MODELS = ROOT / "models"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    pins = json.loads(PINS.read_text())
    if len(sys.argv) >= 2 and sys.argv[1] == "--list":
        for repo, rec in pins.items():
            for f, m in rec["files"].items():
                print(f"{repo}\t{rec['sha'][:12]}\t{f}\t{(m['size'] or 0) / 1e9:.1f} GB")
        return 0
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    repo, files = sys.argv[1], sys.argv[2:]
    rec = pins[repo]
    rev = rec["sha"]
    dest_dir = MODELS / repo.replace("/", "__") / rev
    dest_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")
    for f in files:
        meta = rec["files"][f]
        dest = dest_dir / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size == meta["size"]:
            print(f"have {dest.name}")
            continue
        part = dest.with_suffix(dest.suffix + ".part")
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{f}"
        cmd = ["curl", "-L", "--fail", "--retry", "5", "--retry-delay", "10", "-C", "-", "-o", str(part), url]
        if token:
            cmd[1:1] = ["-H", f"Authorization: Bearer {token}"]
        print(f"get  {f} ({(meta['size'] or 0) / 1e9:.1f} GB)", flush=True)
        for attempt in range(30):  # the devbox proxy drops long transfers now and then; -C - resumes
            rc = subprocess.run(cmd).returncode
            if rc == 0 or (part.exists() and part.stat().st_size == meta["size"]):
                break
            print(f"curl exit {rc}, resuming (attempt {attempt + 1})", flush=True)
            time.sleep(10)
        size = part.stat().st_size
        if size != meta["size"]:
            print(f"size mismatch for {f}: {size} != {meta['size']}", file=sys.stderr)
            return 1
        digest = sha256_of(part)
        if meta["sha256"] and digest != meta["sha256"]:
            print(f"sha256 mismatch for {f}", file=sys.stderr)
            return 1
        part.rename(dest)
        with (MODELS / "versions.tsv").open("a") as lock:
            lock.write(f"{repo}\t{rev}\t{f}\t{size}\t{digest}\n")
        print(f"ok   {f} {digest[:12]}")
    print(dest_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
