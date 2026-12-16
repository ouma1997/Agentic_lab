"""SQLite storage, protocol-scoped sessions and model-assisted extraction for Agentic Lab memory.

Agents reach memory through labtools.memory (search_lab_memory / store_lab_memory).
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel, Field

from core.session import app_session
from utils.logger import MolLog
from utils.session_artifacts import (
    clear_active_collection_timestamp,
    coerce_collection_timestamp_from_db_identifier,
    ensure_session_artifacts,
    memory_db_root,
    output_root,
    register_active_collection_timestamp,
    repo_root,
    session_root,
)


# SQLite storage
MEMORY_DB_DIR = memory_db_root()
MEMORY_DB_DIR.mkdir(parents=True, exist_ok=True)
MEMORY_DB_DIR_LEGACY = MEMORY_DB_DIR


class MemoryDatabase:
    """Small, inspectable SQLite API used by every memory consumer."""

    def __init__(self, collection_id: str, db_path: Path | str | None = None):
        self.collection_timestamp = collection_id
        self.db_path = Path(db_path) if db_path is not None else self._path_for(collection_id)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_database()

    @staticmethod
    def _path_for(collection_id: str) -> Path:
        candidates = [
            MEMORY_DB_DIR / f"{collection_id}.db",
            MEMORY_DB_DIR / f"session_{collection_id}.db",
            MEMORY_DB_DIR / f"memories_{collection_id}.db",
        ]
        return next((path for path in candidates if path.exists()), candidates[0])

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(str(self.db_path), timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize_database(self) -> None:
        with self.connect() as connection:
            connection.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    session_id INTEGER,
                    agent_name TEXT,
                    memory_type TEXT,
                    memory_data TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS procedural_memory (
                    key TEXT PRIMARY KEY,
                    prompt TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS collection_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_memories_type_agent_created
                    ON memories(memory_type, agent_name, created_at);
                """
            )

    def store_memory(
        self,
        memory_id: str,
        session_id: int,
        agent_name: str,
        memory_type: str,
        memory_data: dict[str, Any],
    ) -> bool:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO memories (id, session_id, agent_name, memory_type, memory_data)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    session_id=excluded.session_id,
                    agent_name=excluded.agent_name,
                    memory_type=excluded.memory_type,
                    memory_data=excluded.memory_data
                """,
                (
                    memory_id,
                    session_id,
                    agent_name,
                    memory_type,
                    json.dumps(memory_data, default=str),
                ),
            )
        return True

    def get_all_memories(
        self,
        *,
        memory_type: str | None = None,
        agent_name: str | None = None,
        newest_first: bool = False,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if memory_type:
            clauses.append("memory_type = ?")
            params.append(memory_type)
        if agent_name:
            clauses.append("agent_name = ?")
            params.append(agent_name)
        query = "SELECT id, session_id, agent_name, memory_type, memory_data, created_at FROM memories"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += f" ORDER BY created_at {'DESC' if newest_first else 'ASC'}"
        if limit is not None:
            query += " LIMIT ?"
            params.append(max(0, int(limit)))
        with self.connect() as connection:
            rows = connection.execute(query, params).fetchall()
        records = []
        for row in rows:
            try:
                data = json.loads(row["memory_data"])
            except (TypeError, json.JSONDecodeError):
                continue
            records.append(
                {
                    "id": row["id"],
                    "session_id": row["session_id"],
                    "agent_name": row["agent_name"],
                    "memory_type": row["memory_type"],
                    "data": data,
                    "created_at": row["created_at"],
                }
            )
        return records

    def get_memories(self, session_id: int | None = None) -> list[dict[str, Any]]:
        records = self.get_all_memories()
        if session_id is not None:
            records = [record for record in records if record["session_id"] == session_id]
        return [record["data"] for record in records]

    def search_memories(
        self,
        query: str = "",
        *,
        memory_type: str = "semantic_memory",
        agent_name: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        records = self.get_all_memories(memory_type=memory_type, newest_first=True)
        terms = {term for term in query.casefold().split() if len(term) > 2}

        def score(record: dict[str, Any]) -> tuple[int, int, str]:
            data = record["data"]
            text = f"{data.get('title', '')} {data.get('description', '')}".casefold()
            return (
                sum(term in text for term in terms),
                int(bool(agent_name) and record.get("agent_name") == agent_name),
                str(record.get("created_at", "")),
            )

        if terms:
            matches = [record for record in records if score(record)[0] > 0]
            records = matches or records
        records.sort(key=score, reverse=True)
        return records[: max(1, int(limit))]

    def store_procedural_memory(self, key: str, prompt: str) -> bool:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO procedural_memory (key, prompt, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET
                    prompt=excluded.prompt,
                    updated_at=CURRENT_TIMESTAMP
                """,
                (key, prompt),
            )
        return True

    def get_procedural_memory(self, key: str) -> str | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT prompt FROM procedural_memory WHERE key = ?", (key,)
            ).fetchone()
        return row["prompt"] if row else None

    def set_collection_metadata(self, key: str, value: Any) -> bool:
        if not key:
            return False
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO collection_metadata (key, value, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET
                    value=excluded.value,
                    updated_at=CURRENT_TIMESTAMP
                """,
                (str(key), str(value)),
            )
        return True

    def get_collection_metadata(self, key: str) -> str | None:
        if not key:
            return None
        with self.connect() as connection:
            row = connection.execute(
                "SELECT value FROM collection_metadata WHERE key = ?", (str(key),)
            ).fetchone()
        return row["value"] if row else None

    def set_collection_start_timestamp(
        self, timestamp: str, protocol_name: str | None = None
    ) -> bool:
        self.set_collection_metadata("collection_start_timestamp", timestamp)
        if protocol_name:
            self.set_collection_metadata("protocol_name", protocol_name)
        return True

    def get_collection_start_timestamp(self) -> str | None:
        return self.get_collection_metadata("collection_start_timestamp")

    def delete_database(self) -> bool:
        if not self.db_path.exists():
            return False
        self.db_path.unlink()
        return True

    @staticmethod
    def get_all_memories_for_protocol(protocol_name: str) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for path in sorted(MEMORY_DB_DIR.glob("*.db")):
            database = MemoryDatabase(path.stem, path)
            if database.get_collection_metadata("protocol_name") == protocol_name:
                records.extend(database.get_all_memories())
        return records


# Public compatibility name used throughout the existing agents.
PersistentMemoryDatabase = MemoryDatabase


# Memory sessions and automatic extraction
MEMORY_AVAILABLE = True


class BiologicalImplicationMemory(BaseModel):
    id: str = ""
    title: str = Field(description="Brief descriptive title (3-8 words)")
    description: str = Field(
        description="Scientific finding with measurements, results, or knowledge (1-3 sentences)"
    )
    evidence_message_ids: list[int] = Field(default_factory=list)
    confidence: str = "high"
    domain: str = "biology"


class BiologicalImplicationBatch(BaseModel):
    findings: list[BiologicalImplicationMemory] = Field(default_factory=list)


EXTRACTION_INSTRUCTIONS = (
    "Extract reusable scientific findings from the conversation. Consider tool calls and outputs, "
    "especially multiscale and vision analysis. Preserve measurements, analysis summaries, and "
    "literature findings. Return distinct findings only; omit raw prompts, progress messages, "
    "secrets, temporary paths, and unsupported conclusions."
)


def _message_text(message: Any, index: int) -> str:
    role = getattr(message, "type", message.__class__.__name__)
    name = getattr(message, "name", "")
    content = getattr(message, "content", "")
    if not isinstance(content, str):
        content = json.dumps(content, default=str)
    return f"[{index}] {role}{f'/{name}' if name else ''}: {content[:5000]}"


class DatabaseMemoryExtractor:
    """Model-assisted extraction whose outputs are persisted only in SQLite."""

    def extract(self, messages: list[Any], agent_name: str) -> list[dict[str, Any]]:
        if not messages:
            return []
        try:
            from runtime.providers import model_for

            llm = model_for("memory")                  # models.yaml: use.memory
            extractor = llm.with_structured_output(BiologicalImplicationBatch)
            transcript = "\n".join(
                _message_text(message, index) for index, message in enumerate(messages[-30:])
            )
            result = extractor.invoke(
                f"{EXTRACTION_INSTRUCTIONS}\nProducing agent: {agent_name}\n\n{transcript}"
            )
            findings = result.findings if hasattr(result, "findings") else result.get("findings", [])
            return [
                finding.model_dump() if hasattr(finding, "model_dump") else dict(finding)
                for finding in findings
            ]
        except Exception as exc:
            MolLog.debug("Memory", f"Semantic extraction unavailable: {exc}")
            return []


class MemorySession:
    def __init__(
        self,
        session_id: int,
        protocol_name: str,
        agent_name: str = "MolAgent",
        collection_timestamp: str | None = None,
        db_path: Path | None = None,
    ):
        self.session_id = session_id
        self.protocol_name = protocol_name
        self.agent_name = agent_name
        self.is_active = True
        self.tracked_memories: list[dict[str, Any]] = []
        self.collection_timestamp = self._collection_id(collection_timestamp, db_path)
        self.persistent_db = PersistentMemoryDatabase(self.collection_timestamp, db_path=db_path)
        self.db_path = self.persistent_db.db_path
        self.extractor = DatabaseMemoryExtractor()

        self.persistent_db.set_collection_start_timestamp(
            self.collection_timestamp, protocol_name
        )
        artifacts = ensure_session_artifacts(self.collection_timestamp)
        try:
            artifact_path = artifacts.root.relative_to(repo_root())
        except ValueError:
            artifact_path = artifacts.root
        self.persistent_db.set_collection_metadata("session_artifacts_dir", artifact_path)
        register_active_collection_timestamp(self.collection_timestamp)

    @staticmethod
    def _collection_id(collection_timestamp: str | None, db_path: Path | None) -> str:
        if collection_timestamp:
            return collection_timestamp
        if db_path:
            identifier = coerce_collection_timestamp_from_db_identifier(db_path.name)
            if identifier:
                return identifier
            try:
                stored = MemoryDatabase("inspect", db_path).get_collection_start_timestamp()
                if stored:
                    return stored
            except Exception:
                pass
        return datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    def get_procedural_prompt(self, key: str) -> str | None:
        return self.persistent_db.get_procedural_memory(key)

    def extract_memories(
        self, messages: list[Any], agent_name: str | None = None
    ) -> list[dict[str, Any]]:
        return self.extractor.extract(messages, agent_name or self.agent_name)

    def set_session_name(self, name: str) -> bool:
        safe_name = "".join(
            character for character in name if character.isalnum() or character in " _-"
        ).strip().replace(" ", "_")
        if not safe_name:
            return False
        old_path = self.db_path
        new_path = old_path.with_name(f"{safe_name}.db")
        if new_path != old_path and new_path.exists():
            return False
        try:
            self.persistent_db.set_collection_metadata("session_name", name)
            if new_path != old_path:
                old_path.rename(new_path)
                old_artifacts = session_root(self.collection_timestamp)
                new_artifacts = session_root(safe_name)
                if old_artifacts.exists() and not new_artifacts.exists():
                    shutil.move(str(old_artifacts), str(new_artifacts))
                self.persistent_db.db_path = new_path
                self.db_path = new_path
            self.collection_timestamp = safe_name
            self.persistent_db.collection_timestamp = safe_name
            self.persistent_db.set_collection_metadata(
                "collection_start_timestamp", safe_name
            )
            register_active_collection_timestamp(safe_name)
            return True
        except OSError as exc:
            MolLog.error("Memory", f"Failed to name memory session: {exc}")
            return False

    def save_checkpoint(self) -> str | None:
        try:
            path = ensure_session_artifacts(self.collection_timestamp).root
            path.mkdir(parents=True, exist_ok=True)
            checkpoint = path / f"Mem_{self.collection_timestamp}_checkpoint.json"
            checkpoint.write_text(
                json.dumps(
                    {
                        "protocol_name": self.protocol_name,
                        "collection_timestamp": self.collection_timestamp,
                        "session_id": self.session_id,
                        "stopped": False,
                        "saved_at": datetime.now().isoformat(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            return str(checkpoint)
        except OSError as exc:
            MolLog.error("Memory", f"Failed to save checkpoint: {exc}")
            return None

    def finalize_and_save(self) -> str | None:
        try:
            records = self.persistent_db.get_all_memories(memory_type="semantic_memory")
            unique = {record["id"]: record["data"] for record in records}
            path = ensure_session_artifacts(self.collection_timestamp).root
            path.mkdir(parents=True, exist_ok=True)
            final_file = path / f"Mem_{self.collection_timestamp}.json"
            final_file.write_text(
                json.dumps(
                    {
                        "protocol_name": self.protocol_name,
                        "collection_timestamp": self.collection_timestamp,
                        "session_id": self.session_id,
                        "stopped": True,
                        "saved_at": datetime.now().isoformat(),
                        "semantic_memories": list(unique.values()),
                        "semantic_memory_count": len(unique),
                    },
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )
            return str(final_file)
        except (OSError, sqlite3.Error) as exc:
            MolLog.error("Memory", f"Failed to finalize memory session: {exc}")
            return None


def _normalize_text(text: str) -> str:
    return " ".join((text or "").casefold().split())


def _similarity(first: str, second: str) -> float:
    left, right = set(_normalize_text(first).split()), set(_normalize_text(second).split())
    return len(left & right) / len(left | right) if left and right else 0.0


def _is_similar_memory(
    title: str, description: str, existing_memories: list[dict[str, Any]]
) -> bool:
    normalized_title = _normalize_text(title)
    normalized_description = _normalize_text(description)
    for memory in existing_memories:
        existing_title = memory.get("title", "")
        existing_description = memory.get("description", "")
        title_score = _similarity(title, existing_title)
        description_score = _similarity(description, existing_description)
        if normalized_title and normalized_title == _normalize_text(existing_title):
            return True
        if normalized_description and normalized_description == _normalize_text(existing_description):
            return True
        if title_score > 0.75 or description_score > 0.65:
            return True
        if title_score > 0.5 and description_score > 0.5:
            return True
    return False


class MemorySessionManager:
    def __init__(self):
        self.active_sessions: dict[str, MemorySession] = {}
        self.current_protocol: str | None = None
        self._next_session_id = self._get_next_session_id()

    @staticmethod
    def _get_next_session_id() -> int:
        maximum = 0
        sessions = output_root() / "sessions"
        for path in sessions.glob("session_*/Mem_*.json") if sessions.exists() else ():
            try:
                maximum = max(maximum, int(json.loads(path.read_text()).get("session_id", 0)))
            except (OSError, ValueError, json.JSONDecodeError):
                continue
        return maximum + 1

    @staticmethod
    def _newest_first(paths) -> list[Path]:
        return sorted(paths, key=lambda path: path.stat().st_mtime, reverse=True)

    @staticmethod
    def _matches_unfinalized(path: Path, protocol_name: str) -> bool:
        try:
            database = MemoryDatabase(path.stem, path)
            return (
                database.get_collection_metadata("protocol_name") == protocol_name
                and database.get_collection_metadata("status") != "finalized"
            )
        except (OSError, sqlite3.Error):
            return False

    def _find_existing_database(self, protocol_name: str) -> Path | None:
        candidates = list(MEMORY_DB_DIR.glob("*.db"))
        sessions = output_root() / "sessions"
        if sessions.exists():
            candidates.extend(sessions.glob("session_*/memory.db"))
        return next(
            (
                path
                for path in self._newest_first(candidates)
                if self._matches_unfinalized(path, protocol_name)
            ),
            None,
        )

    def start_session(
        self,
        protocol_name: str,
        agent_name: str = "MolAgent",
        force_new: bool = False,
        protocol_text: str | None = None,
        db_path: Path | None = None,
    ) -> MemorySession | None:
        if not protocol_name:
            return None
        if db_path is None:
            loaded = app_session.get("loaded_memory_database")
            if loaded and Path(str(loaded)).is_file():
                db_path = Path(str(loaded))
            elif loaded and (MEMORY_DB_DIR / Path(str(loaded)).name).is_file():
                db_path = MEMORY_DB_DIR / Path(str(loaded)).name

        existing = self.get_active_session(protocol_name) if not force_new else None
        if existing and (db_path is None or existing.db_path.resolve() == db_path.resolve()):
            existing.agent_name = agent_name
            if protocol_text:
                existing.persistent_db.set_collection_metadata("protocol_text", protocol_text)
            register_active_collection_timestamp(existing.collection_timestamp)
            return existing

        if db_path is None and not force_new:
            db_path = self._find_existing_database(protocol_name)
        collection_id = (
            coerce_collection_timestamp_from_db_identifier(db_path.name) if db_path else None
        )
        try:
            session = MemorySession(
                self._next_session_id,
                protocol_name,
                agent_name,
                collection_timestamp=collection_id,
                db_path=db_path,
            )
            self._next_session_id += 1
            if protocol_text:
                session.persistent_db.set_collection_metadata("protocol_text", protocol_text)
            self.active_sessions[f"{protocol_name}_{agent_name}"] = session
            self.current_protocol = protocol_name
            return session
        except (OSError, sqlite3.Error) as exc:
            MolLog.error("Memory", f"Failed to start session: {exc}")
            return None

    def get_active_session(self, protocol_name: str | None = None) -> MemorySession | None:
        target = protocol_name or self.current_protocol
        if target:
            normalized = target.removesuffix(".md").strip().casefold()
            for session in self.active_sessions.values():
                session_name = session.protocol_name.removesuffix(".md").strip().casefold()
                if session.is_active and session_name == normalized:
                    return session
            # A named protocol must never resolve to another protocol's memory.
            return None
        active = [session for session in self.active_sessions.values() if session.is_active]
        return active[0] if len(active) == 1 else None

    def stop_memory_collection(self, protocol_name: str | None = None) -> str | None:
        session = self.get_active_session(protocol_name)
        if session is None:
            return None
        session.is_active = False
        session.persistent_db.set_collection_metadata("status", "finalized")
        saved = session.finalize_and_save()
        clear_active_collection_timestamp()
        self.active_sessions = {
            key: value for key, value in self.active_sessions.items() if value is not session
        }
        if self.current_protocol == session.protocol_name:
            self.current_protocol = None
        return saved

    def get_active_session_info(
        self, protocol_name: str | None = None
    ) -> dict[str, Any] | None:
        session = self.get_active_session(protocol_name)
        if session is None:
            return None
        return {
            "session_id": session.session_id,
            "collection_timestamp": session.collection_timestamp,
            "protocol_name": session.protocol_name,
            "agent_name": session.agent_name,
            "database": str(session.db_path),
        }

    def end_session(self, protocol_name: str | None = None) -> str | None:
        session = self.get_active_session(protocol_name)
        return session.save_checkpoint() if session else None

    end_streamlit_session = end_session

    def _store_semantic(
        self,
        session: MemorySession,
        finding: dict[str, Any],
        agent_name: str,
    ) -> bool:
        title = str(finding.get("title", "")).strip()
        description = str(finding.get("description", "")).strip()
        if not title and not description:
            return False
        existing = session.persistent_db.get_memories()
        if _is_similar_memory(title, description, existing):
            return False
        memory_id = finding.get("id") or (
            f"mem_{session.session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        )
        payload = {
            "type": "semantic_memory",
            "id": memory_id,
            "title": title,
            "description": description,
            "evidence_message_ids": finding.get("evidence_message_ids", []),
            "confidence": finding.get("confidence", "medium"),
            "domain": finding.get("domain", "biology"),
            "agent": agent_name,
            "timestamp": finding.get("timestamp", datetime.now().isoformat()),
        }
        return session.persistent_db.store_memory(
            memory_id, session.session_id, agent_name, "semantic_memory", payload
        )

    def extract_and_store_interaction(
        self, messages: list[Any], agent_name: str | None = None
    ) -> bool:
        session = self.get_active_session()
        if session is None:
            return False
        producer = agent_name or session.agent_name
        logged = self.store_interaction_log(messages, producer)
        findings = session.extract_memories(messages[-50:], producer)
        stored = sum(self._store_semantic(session, finding, producer) for finding in findings)
        return bool(stored or logged)

    def add_semantic_memory(
        self,
        title: str,
        description: str,
        agent_name: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> bool:
        session = self.get_active_session()
        if session is None:
            return False
        return self._store_semantic(
            session,
            {"title": title, "description": description, **(extra or {})},
            agent_name or session.agent_name,
        )

    def store_interaction_log(
        self, messages: list[Any], agent_name: str | None = None
    ) -> bool:
        session = self.get_active_session()
        if session is None or not messages:
            return False
        recent = messages[-30:]
        last_human = next(
            (message for message in reversed(recent) if getattr(message, "type", None) == "human"),
            None,
        )
        window = recent[recent.index(last_human) :] if last_human in recent else recent[-5:]
        ai_messages = [message for message in window if getattr(message, "type", None) == "ai"]
        tool_messages = [message for message in window if getattr(message, "type", None) == "tool"]
        interaction_id = (
            f"turn_{session.session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        )
        payload = {
            "type": "interaction_log",
            "id": interaction_id,
            "agent": agent_name or session.agent_name,
            "timestamp": datetime.now().isoformat(),
            "human": str(getattr(last_human, "content", ""))[:2000] or None,
            "ai": str(getattr(ai_messages[-1], "content", ""))[:4000] if ai_messages else None,
            "tool_calls": [
                call
                for message in ai_messages
                for call in (getattr(message, "tool_calls", None) or [])
            ],
            "tool_results": [
                {
                    "tool_name": getattr(message, "name", None),
                    "summary": str(getattr(message, "content", ""))[:500],
                    "tool_call_id": getattr(message, "tool_call_id", None),
                }
                for message in tool_messages
            ],
        }
        return session.persistent_db.store_memory(
            interaction_id,
            session.session_id,
            agent_name or session.agent_name,
            "interaction_log",
            payload,
        )


def get_memory_manager() -> MemorySessionManager:
    """Return the manager owned by the current UI or WebSocket session."""
    manager = app_session.get("memory_manager_instance")
    if manager is None:
        manager = MemorySessionManager()
        app_session.memory_manager_instance = manager
    return manager


def capture_interaction(messages: list[Any], agent_name: str = "MolAgent") -> bool:
    """Extract durable findings from a finished conversation into the session's memory.

    Work in a project evolves the project's memory (memory.consolidation). Otherwise the collection
    is the active protocol's, or the loaded database's, or General_Analysis.
    """
    messages = list(messages or [])
    if not messages:
        return False
    if app_session.get("project"):
        from memory.consolidation import capture_conversation

        return bool(capture_conversation(app_session.get("project"), messages))
    manager = get_memory_manager()
    protocol = app_session.get("current_protocol_filename")
    loaded = app_session.get("loaded_memory_database")
    if not protocol and loaded:
        try:
            protocol = PersistentMemoryDatabase("inspect", Path(str(loaded))).get_collection_metadata("protocol_name")
        except (OSError, sqlite3.Error):
            protocol = None
    protocol = protocol or manager.current_protocol or "General_Analysis"
    if manager.get_active_session(protocol) is None:
        db_path = Path(str(loaded)) if loaded and Path(str(loaded)).is_file() else None
        if manager.start_session(protocol, agent_name, db_path=db_path) is None:
            return False
    return manager.extract_and_store_interaction(messages, agent_name)


# Protocol-scoped search and storage context
class AgentMemoryContext:
    """Load, search, format, and store memories for one producing agent."""

    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.session: Any = None

    @staticmethod
    def _database_path(identifier: str | None) -> Path | None:
        if not identifier:
            return None
        supplied = Path(identifier).expanduser()
        candidates = [supplied]
        if not supplied.is_absolute():
            candidates.extend(
                [
                    MEMORY_DB_DIR / supplied,
                    MEMORY_DB_DIR / f"{supplied}.db",
                    MEMORY_DB_DIR / f"memories_{supplied}.db",
                    MEMORY_DB_DIR / f"session_{supplied}.db",
                ]
            )
        return next((path for path in candidates if path.is_file()), None)

    def load(
        self,
        protocol_name: str | None = None,
        *,
        force_new: bool = False,
        database_identifier: str | None = None,
    ):
        manager = get_memory_manager()
        database_path = self._database_path(database_identifier)
        protocol = protocol_name or manager.current_protocol or "General_Analysis"

        if force_new or database_path is not None:
            self.session = manager.start_session(
                protocol,
                self.agent_name,
                force_new=force_new,
                db_path=database_path,
            )
        else:
            self.session = manager.get_active_session(protocol_name)
            if self.session is None and protocol_name:
                self.session = manager.start_session(protocol, self.agent_name)

        if self.session is not None:
            manager.current_protocol = self.session.protocol_name
        return self.session

    def relevant(self, query: str = "", limit: int = 10) -> list[dict[str, Any]]:
        session = self.session or self.load()
        if session is None:
            return []

        database = session.persistent_db
        if hasattr(database, "search_memories"):
            return database.search_memories(
                query=query,
                agent_name=self.agent_name,
                limit=limit,
            )

        # Compatibility for database adapters implementing the original read API.
        records = [
            record
            for record in database.get_all_memories()
            if record.get("memory_type") == "semantic_memory"
        ]
        terms = {term for term in query.casefold().split() if len(term) > 2}

        def score(record: dict[str, Any]) -> tuple[int, int, str]:
            data = record.get("data", {})
            text = f"{data.get('title', '')} {data.get('description', '')}".casefold()
            return (
                sum(term in text for term in terms),
                int(record.get("agent_name") == self.agent_name),
                str(record.get("created_at", "")),
            )

        matching = [record for record in records if not terms or score(record)[0] > 0]
        records = matching or records
        records.sort(key=score, reverse=True)
        return records[: max(1, limit)]

    def format(self, query: str = "", limit: int = 10) -> str:
        records = self.relevant(query=query, limit=limit)
        if not records:
            return "No relevant stored memories."

        lines = []
        for record in records:
            data = record.get("data", {})
            title = data.get("title") or "Untitled finding"
            description = data.get("description") or ""
            confidence = data.get("confidence", "unknown")
            producer = record.get("agent_name", data.get("agent", "unknown"))
            lines.append(f"- {title} [{confidence}; {producer}]: {description}")
        return "\n".join(lines)

    def store(
        self,
        title: str,
        description: str,
        *,
        confidence: str = "medium",
        domain: str = "biology",
        protocol_name: str | None = None,
    ) -> bool:
        if self.session is None and self.load(protocol_name or "General_Analysis") is None:
            return False
        return get_memory_manager().add_semantic_memory(
            title=title,
            description=description,
            agent_name=self.agent_name,
            extra={"confidence": confidence, "domain": domain},
        )


__all__ = [
    "BiologicalImplicationMemory",
    "DatabaseMemoryExtractor",
    "MEMORY_AVAILABLE",
    "MEMORY_DB_DIR",
    "MEMORY_DB_DIR_LEGACY",
    "MemoryDatabase",
    "MemorySession",
    "MemorySessionManager",
    "PersistentMemoryDatabase",
    "get_memory_manager",
    "AgentMemoryContext",
    "capture_interaction",
]
