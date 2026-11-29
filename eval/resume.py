"""Append-only checkpoints that survive a power cut: every line is fsynced, a torn last line is cut off on resume."""
import json
import os
import sys
from pathlib import Path


def read_jsonl(path: Path, repair: bool = False) -> list[dict]:
    """The records of a JSON-lines file ([] if missing). A last line cut short by a crash is dropped (and, with
    repair, truncated from the file so appends start clean); a bad line before the last is an error."""
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.split(b"\n")
    recs, good_end, pos = [], 0, 0
    for i, line in enumerate(lines):
        end = pos + len(line) + 1
        if line.strip():
            try:
                recs.append(json.loads(line))
            except ValueError:  # JSONDecodeError, or UnicodeDecodeError for a NUL-filled tail
                if any(l.strip() for l in lines[i + 1:]):
                    raise ValueError(f"{path}: bad JSON on line {i + 1}, not the last line: fix it by hand")
                print(f"{path}: dropping a torn last line ({len(line)} bytes)", file=sys.stderr)
                break
        good_end = min(end, len(data))
        pos = end
    if repair and good_end < len(data):
        with path.open("r+b") as f:
            f.truncate(good_end)
            f.flush()
            os.fsync(f.fileno())
    elif repair and data and not data.endswith(b"\n"):  # whole last record, newline lost
        with path.open("ab") as f:
            f.write(b"\n")
            f.flush()
            os.fsync(f.fileno())
    return recs


def append_jsonl(f, rec: dict) -> None:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    f.flush()
    os.fsync(f.fileno())


def write_atomic(path: Path, text: str) -> None:
    """Write text so that a crash leaves either the old file or the new one, never a half-written one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
