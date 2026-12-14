"""Append-only JSONL logs, so long jobs can stop at any time and resume.

Each finished unit of work is appended and flushed at once. On restart, the
job reads the log and skips work that is already done. A crash or Ctrl+C
loses at most the unit in progress. A half-written last line is ignored.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break  # torn last line from a hard stop
    return rows


def append_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()
        os.fsync(f.fileno())


def repair_jsonl(path: Path) -> None:
    """Rewrite the file without a torn last line, so new appends stay valid."""
    rows = read_jsonl(path)
    if path.exists():
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp, path)
