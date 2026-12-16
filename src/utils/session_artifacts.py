"""
Session-scoped artifact storage.

Creates and manages a per-session artifacts directory rooted at:
  output/sessions/session_{collection_timestamp}/

The session ID is the memory database collection_start_timestamp.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import base64
import os

from core.session import app_session, has_bound_session


@dataclass(frozen=True)
class SessionArtifacts:
    collection_timestamp: str
    root: Path

    def agent_dir(self, agent: str) -> Path:
        p = self.root / agent
        p.mkdir(parents=True, exist_ok=True)
        return p


def repo_root() -> Path:
    """The repository root: the directory holding src/, protocols/, output/, recordings/.

    Source code lives under src/, data does not. Anything that needs a data
    directory should come through here (or the helpers below) rather than counting
    `parents[N]` from its own file, which is what broke when the code moved.
    """
    return Path(__file__).resolve().parents[2]


def data_root() -> Path:
    """Where data directories live: the repo root, unless AGENTIC_LAB_DATA_ROOT relocates them.

    The test suite sets the variable so a test run never writes into the real output/,
    protocols/, saved_chats/ or memory databases.
    """
    configured = os.getenv("AGENTIC_LAB_DATA_ROOT")
    return Path(configured).expanduser().resolve() if configured else repo_root()


_workspace_root = data_root


def memory_db_root() -> Path:
    """Folder holding the SQLite memory databases."""
    return data_root() / "src" / "memory" / "databases"


def output_root() -> Path:
    """Project output folder for all generated results (sessions, reports, etc.)."""
    return _workspace_root() / "output"


def protocols_root() -> Path:
    """Project protocols folder (uploaded/generated .md files)."""
    return _workspace_root() / "protocols"


def projects_root() -> Path:
    """Research projects: one folder each, with the project's persona protocol (labtools.projects)."""
    return _workspace_root() / "projects"


def saved_chats_root() -> Path:
    """Project saved chats folder (chat history JSON)."""
    return _workspace_root() / "saved_chats"


def session_root(collection_timestamp: str) -> Path:
    return output_root() / "sessions" / f"session_{collection_timestamp}"


def ensure_session_artifacts(collection_timestamp: str) -> SessionArtifacts:
    root = session_root(collection_timestamp)
    # Lazy creation: don't call mkdir here.
    # It will be called by SessionArtifacts.agent_dir() or other write operations.
    return SessionArtifacts(collection_timestamp=collection_timestamp, root=root)


def safe_copy_to_dir(src_path: str, dest_dir: Path, *, dest_name: Optional[str] = None) -> Optional[Path]:
    try:
        src = Path(src_path)
        if not src.exists():
            return None
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / (dest_name or src.name)
        if dest.resolve() == src.resolve():
            return dest
        if dest.exists():
            # Avoid churn; keep first version.
            return dest
        dest.write_bytes(src.read_bytes())
        return dest
    except Exception:
        return None


def save_b64_image(b64: str, dest_dir: Path, *, filename: str, allow_overwrite: bool = False) -> Optional[Path]:
    try:
        raw = base64.b64decode(b64)
        dest_dir.mkdir(parents=True, exist_ok=True)
        out = dest_dir / filename
        if out.exists() and not allow_overwrite:
            return out
        out.write_bytes(raw)
        return out
    except Exception:
        return None


def coerce_collection_timestamp_from_db_identifier(db_identifier: str) -> Optional[str]:
    """
    Normalizes a DB filename or identifier into a collection timestamp/name.
    - 'memories_YYYYmmdd_HHMMSS' -> 'YYYYmmdd_HHMMSS'
    - 'session_YYYYmmdd_HHMMSS' -> 'YYYYmmdd_HHMMSS'
    - 'custom_name.db' -> 'custom_name'
    """
    s = (db_identifier or "").strip()
    if not s or s == "Select database ...":
        return None
    # Strip file extension
    if s.endswith(".db"):
        s = s[:-3]
    # Strip common prefixes
    if s.startswith("memories_"):
        s = s[len("memories_"):]
    if s.startswith("session_"):
        s = s[len("session_"):]
    # Permissive fallback: trust the resulting string if it has alphanumeric content
    # and is not just a UI placeholder
    return s if s and any(c.isalnum() for c in s) and s != "Select database ..." else None



def get_active_collection_timestamp() -> Optional[str]:
    """
    Reads the active memory DB identifier from the session state and derives
    the collection timestamp (when possible).
    """
    try:
        # 1. Check for explicitly loaded/selected database (High priority User Action)
        dbid = (
            app_session.get("loaded_memory_database")
            or app_session.get("selected_memory_database")
            or app_session.get("memory_database_identifier")
        )
        if dbid and dbid != "Select database ...":
            ts = coerce_collection_timestamp_from_db_identifier(str(dbid))
            if ts:
                return ts

        # 2. Check for active session timestamp in state
        ts = app_session.get("memory_collection_timestamp")
        if isinstance(ts, str) and ts.strip():
            return ts.strip()
            
        # 3. Rename-safe fallback: read collection_start_timestamp from the DB itself.
        if isinstance(dbid, str):
            try:
                import sqlite3

                name = dbid.strip()
                if not name or name == "Select database ...":
                    return None
                db_dir = memory_db_root()
                candidates = [
                    db_dir / name,
                    db_dir / f"{name}.db",
                    db_dir / f"memories_{name}.db",
                    db_dir / f"session_{name}.db"
                ]
                db_path = next((p for p in candidates if p.exists()), None)
                if db_path:
                    conn = sqlite3.connect(str(db_path))
                    cur = conn.cursor()
                    cur.execute("SELECT value FROM collection_metadata WHERE key = ?", ("collection_start_timestamp",))
                    row = cur.fetchone()
                    conn.close()
                    if row and row[0]:
                        ts2 = coerce_collection_timestamp_from_db_identifier(str(row[0]))
                        return ts2 or str(row[0])
            except Exception:
                pass

        # 4. Fallback to the process-wide pointer (Last Resort)
        override = process_session_override()
        if override:
            return override

    except Exception:
        # The session store could not be read at all (e.g. a tool running in a bare
        # thread/callback). Fall back to the process-wide pointer so session-scoped paths
        # still work -- but only where that pointer is meaningful; see below.
        pass
    return process_session_override() or None


# Backward-compatible name for older integrations. The implementation is UI-neutral.
get_active_collection_timestamp_from_streamlit = get_active_collection_timestamp


def process_session_override() -> Optional[str]:
    """The process-wide "current session" pointer -- **only** when no store is bound.

    It exists for legacy unbound worker threads. Explicitly bound frontend and
    server sessions never consult it.

    It must not be consulted when a store *is* bound. The gateway gives every connection its own
    store, and a chat turn registers that connection's memory session here. A second connection,
    whose own store holds no timestamp, would then resolve the first one's -- and write its frames
    into the first connection's artifact directory. That was observed in Phase 5 once a chat turn
    had run, and :func:`core.session.has_bound_session` is what closes it.
    """
    if has_bound_session():
        return None
    v = os.getenv("MOLAGENT_COLLECTION_TIMESTAMP")
    return v.strip() if v else None


def register_active_collection_timestamp(collection_timestamp: str) -> None:
    """Record the current collection timestamp in the session store (and, unbound, the process).

    The session store is the authoritative half and the only one a bound connection writes. Note
    that it is not merely a context variable: the store is a *mutable dict held by reference*, so
    a write from inside ``asyncio.to_thread`` -- which is where the chat graph, and therefore
    ``MemoryManager``, actually runs -- is still visible to the connection afterwards. A plain
    ``ContextVar.set()`` in the copied context would be discarded when the thread returned.
    """
    if not collection_timestamp:
        return
    if not has_bound_session():
        os.environ["MOLAGENT_COLLECTION_TIMESTAMP"] = collection_timestamp
    try:
        app_session.memory_collection_timestamp = collection_timestamp
        artifacts = ensure_session_artifacts(collection_timestamp)
        app_session.session_artifacts_dir = str(artifacts.root)
    except Exception:
        pass


def clear_active_collection_timestamp() -> None:
    """Remove the active timestamp from the session store (and, unbound, the process)."""
    if not has_bound_session():
        os.environ.pop("MOLAGENT_COLLECTION_TIMESTAMP", None)
    try:
        if "memory_collection_timestamp" in app_session:
            del app_session.memory_collection_timestamp
        if "session_artifacts_dir" in app_session:
            del app_session.session_artifacts_dir
    except Exception:
        pass


def get_active_session_dir() -> Optional[Path]:
    """
    Returns the root directory for the currently active session artifacts.
    If no session is active, returns None.
    """
    timestamp = get_active_collection_timestamp()
    if timestamp and timestamp != "Select database ...":
        return ensure_session_artifacts(timestamp).root
    return None


def get_agent_session_dir(agent_name: str) -> Path:
    """
    Returns the directory for a specific agent within the active session.
    If no session is active, falls back to 'output/generated_images/{agent_name}'.
    """
    session_dir = get_active_session_dir()
    if session_dir:
        agent_dir = session_dir / agent_name
    else:
        agent_dir = output_root() / "generated_images" / agent_name
    
    agent_dir.mkdir(parents=True, exist_ok=True)
    return agent_dir


def _resolve_session_base_dir() -> Path:
    """Return the current session root if active, otherwise the workspace root."""
    session_dir = get_active_session_dir()
    return session_dir if session_dir else _workspace_root()


def get_session_directory(relative_path: Union[str, Path]) -> Path:
    """Return a directory rooted in the active session (falls back to workspace)."""
    rel_path = Path(relative_path)
    base = _resolve_session_base_dir()
    target = rel_path if rel_path.is_absolute() else base / rel_path
    target.mkdir(parents=True, exist_ok=True)
    return target


def get_session_generated_images_dir(subpath: str = "") -> Path:
    """Helper for session-scoped generated_images directories."""
    relative = Path("generated_images") / subpath if subpath else Path("generated_images")
    return get_session_directory(relative)


def get_session_output_dir(subpath: str = "") -> Path:
    """Helper for session-scoped output directories."""
    relative = Path("output") / subpath if subpath else Path("output")
    return get_session_directory(relative)


def get_session_uploaded_dir(subpath: str = "") -> Path:
    """Helper for session-scoped uploads storage."""
    relative = Path("uploads") / subpath if subpath else Path("uploads")
    return get_session_directory(relative)
