"""The desk's session logs (DeepSeek Harness): where they are and how to read them.

Each desk session is a zstd-compressed JSON-lines log, DSH_HOME/sessions/*/session-*/session.v4.jsonl.zstd.
The first row is the session ({"type": "session", "id", "cwd"}); the rest are events with a "seq",
e.g. user/message, assistant/message (with data.usage: input/output tokens), tool/call, tool/result.
Read by memory.consolidation (findings) and runtime.usage (token use).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterator


def desk_home() -> Path:
    """DSH_HOME, as the desk launcher sets it."""
    return Path(os.getenv("DSH_HOME") or Path.home() / ".agentic_lab" / "dsh")


def read_log(path: Path) -> list[dict]:
    import zstandard

    raw = zstandard.ZstdDecompressor().stream_reader(path.read_bytes()).read()
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def session_logs() -> Iterator[tuple[Path, list[dict]]]:
    """Every desk session's log and rows, oldest file first."""
    for path in sorted(desk_home().glob("sessions/*/session-*/session.v4.jsonl.zstd")):
        try:
            rows = read_log(path)
        except (OSError, ValueError):
            continue                                    # a log being written or damaged
        if rows:
            yield path, rows


def project_of(directory: str | Path) -> Path | None:
    """The project folder (it holds project.json) containing a directory, if any."""
    for folder in (Path(directory), *Path(directory).parents):
        if (folder / "project.json").is_file():
            return folder
    return None
