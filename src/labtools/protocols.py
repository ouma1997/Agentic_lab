"""The lab's protocols: list, read, save and activate them.

The active protocol lives in the session (`current_protocol_text`, `current_protocol_filename`),
where both front ends and the AR gateway read it. While an AR session is live
(`observer_ws_agent` is set) a different protocol is never swapped in under the researcher: it is
staged in `staged_protocol_text`, and the gateway asks before applying it.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from core.session import app_session
from utils.session_artifacts import protocols_root


def _title(text: str, fallback: str = "protocol") -> str:
    for line in text.splitlines():
        if line.strip().startswith("#"):
            return line.strip("# ").strip()
    return fallback


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:60] or "protocol"


def _path(name: str) -> Path:
    path = protocols_root() / Path(name).name          # a bare file name only: no directories
    return path if path.suffix else path.with_suffix(".md")


def _live_xr_would_change(text: str) -> bool:
    current = (app_session.get("current_protocol_text") or "").strip()
    return app_session.get("observer_ws_agent") is not None and text.strip() != current


def _set_active(text: str, filename: str) -> None:
    app_session.current_protocol_text = text
    app_session.current_protocol_filename = filename
    app_session.staged_protocol_text = None
    try:  # memory collections are scoped by protocol
        from memory import get_memory_manager

        if not app_session.get("loaded_memory_database"):
            get_memory_manager().start_session(filename, app_session.get("agent_mode") or "MolAgent",
                                               protocol_text=text)
    except Exception:
        pass


def _activate(text: str, filename: str) -> str:
    if _live_xr_would_change(text):
        app_session.staged_protocol_text = text
        return (f"Not activated: AR guidance is using {app_session.get('current_protocol_filename') or 'the current protocol'}. "
                f"{filename} is staged; the researcher confirms the switch on the headset.")
    _set_active(text, filename)
    return f"Active protocol: {filename}."


def list_protocols() -> str:
    """List the lab's protocol files with their titles, and mark the active one."""
    root = protocols_root()
    active = app_session.get("current_protocol_filename")
    files = sorted(root.glob("*.md")) if root.is_dir() else []
    if not files:
        return "No protocols saved yet."
    return "\n".join(f"{'* ' if p.name == active else '- '}{p.name}: {_title(p.read_text(errors='ignore'), p.stem)}"
                     for p in files)


def read_protocol(name: str = "") -> str:
    """Read a protocol. Without a name, return the active protocol.

    Args:
        name: protocol file name from list_protocols; empty for the active protocol.
    """
    if not name:
        text = app_session.get("current_protocol_text")
        if not text:
            return "Error: no active protocol. Use list_protocols, then read_protocol(name)."
        return f"Active protocol: {app_session.get('current_protocol_filename') or 'unnamed'}\n\n{text}"
    path = _path(name)
    if not path.is_file():
        return f"Error: no protocol named {name}. Use list_protocols."
    return path.read_text(encoding="utf-8")


def save_protocol(content: str, title: str = "", activate: bool = True) -> str:
    """Save a protocol (Markdown) to the lab's protocol library and, by default, make it active.

    Args:
        content: the full protocol in Markdown, starting with a '# Title' line.
        title: optional title used for the file name; defaults to the first heading.
        activate: make it the active protocol (staged instead during live AR guidance).
    """
    if not content or not content.strip():
        return "Error: the protocol is empty."
    root = protocols_root()
    root.mkdir(parents=True, exist_ok=True)
    stem = f"{_slug(title or _title(content))}_{datetime.now():%Y%m%d_%H%M%S}"
    path = root / f"{stem}.md"
    counter = 1
    while path.exists():
        path = root / f"{stem}_{counter}.md"
        counter += 1
    path.write_text(content, encoding="utf-8")
    message = f"Saved protocols/{path.name}."
    return f"{message} {_activate(content, path.name)}" if activate else message


def activate_protocol(name: str) -> str:
    """Make a saved protocol the active one (staged instead during live AR guidance).

    Args:
        name: protocol file name from list_protocols.
    """
    path = _path(name)
    if not path.is_file():
        return f"Error: no protocol named {name}. Use list_protocols."
    return _activate(path.read_text(encoding="utf-8"), path.name)
