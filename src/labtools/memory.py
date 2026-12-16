"""The lab memory tools, over one small interface with two stores.

    ProjectMemory   work in a research project: the project's findings (memory.findings), which
                    evolve (memory.consolidation): repeats confirm, contradictions are flagged,
                    well-confirmed findings become proposed skill rules
    SQLiteMemory    work outside a project, as on the AR glasses today: the protocol-scoped SQLite
                    store in memory/ that the AR gateway uses

LabMemory is the contract (search, store). get_lab_memory(project) picks the store: a project's
memory for a project, otherwise the backend named by AGENTIC_LAB_MEMORY_BACKEND (default "sqlite").
Another store (e.g. Markdown files, like skills) implements the same two methods.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Protocol

from core.session import app_session


class LabMemory(Protocol):
    def search(self, query: str, *, project: str | None = None, limit: int = 8) -> str: ...
    def store(self, title: str, description: str, *, project: str | None = None,
              confidence: str = "medium", evidence: tuple[str, ...] = (), data: tuple[str, ...] = ()) -> str: ...


class ProjectMemory:
    """A research project's findings (projects/<id>/memory.sqlite, summarized in MEMORY.md)."""

    def _store(self, project: str):
        from labtools.projects import project_dir
        from memory.findings import FindingStore

        path = project_dir(project)
        if path is None:
            raise ValueError(f"no project {project}")
        return FindingStore(path)

    def search(self, query, *, project=None, limit=8):
        with self._store(project) as store:
            found = store.search(query, limit)
        return "\n".join(
            f"- #{f['id']} {f['title']}: {f['statement']} ({f['confidence']}; confirmed {f['support']}x"
            f"{'; CONTESTED' if f['status'] == 'contested' else ''}; evidence: {'; '.join(f['evidence'][:4])})"
            for f in found) or "No relevant memories."

    def store(self, title, description, *, project=None, confidence="medium", evidence=(), data=()):
        from memory.findings import RELATED, overlap

        refs, text = [r for r in evidence if r], f"{title} {description}"
        with self._store(project) as store:
            finding, action = store.add(title, description, refs[1:], confidence, refs[0] if refs else "agent note",
                                        list(data))
            support = store.get(finding)["support"]
            # A rewording of a known finding is stored apart; say so, rather than let it pass as a confirmation.
            like = next((f for f in store.search(text, 3) if f["id"] != finding and f["status"] == "active"
                         and overlap(text, f"{f['title']} {f['statement']}") >= RELATED), None)
            store.write_digest()
        if action == "created" and like:
            return (f"Stored as finding #{finding}, apart from the similar #{like['id']} ({like['title']}). The "
                    "next memory sync decides whether they are one finding, confirmed by both sources.")
        return {"created": f"Stored as finding #{finding}.",
                "confirmed": f"Matches finding #{finding}: confirmed, now by {support} sources.",
                "repeated": f"Matches finding #{finding}, already known from this source or this data."}[action]


class SQLiteMemory:
    """Adapter over memory.memory_manager (protocol-scoped SQLite collections, the AR side's store)."""

    def _context(self, project: str | None, source: str = "MolAgent"):
        from memory import AgentMemoryContext

        context = AgentMemoryContext(source)
        context.load(project or app_session.get("current_protocol_filename") or None,
                     database_identifier=app_session.get("loaded_memory_database") or None)
        return context

    def search(self, query, *, project=None, limit=8):
        records = self._context(project).relevant(query=query, limit=limit)
        return "\n".join(
            f"- [{str(r.get('created_at', ''))[:10]}] {r.get('data', {}).get('title', 'Untitled')} "
            f"({r.get('data', {}).get('confidence', '?')}; {r.get('agent_name', '?')}): "
            f"{r.get('data', {}).get('description', '')}" for r in records) or "No relevant memories."

    def store(self, title, description, *, project=None, confidence="medium", evidence=(), data=()):
        refs = (*evidence, *data)
        text = description + (f" (evidence: {'; '.join(refs)})" if refs else "")
        stored = self._context(project, "agent").store(title, text, confidence=confidence,
                                                       protocol_name=project or None)
        return "Stored." if stored else "Error: no memory collection is open."


_BACKENDS = {"sqlite": SQLiteMemory}


def get_lab_memory(project: str | None = None) -> LabMemory:
    if project:
        return ProjectMemory()
    name = os.getenv("AGENTIC_LAB_MEMORY_BACKEND", "sqlite")
    if name not in _BACKENDS:
        raise ValueError(f"Unknown memory backend {name!r}; choose from {sorted(_BACKENDS)}.")
    return _BACKENDS[name]()


def _project(project: str) -> str | None:
    return project or app_session.get("project") or None


def search_lab_memory(query: str, project: str = "", limit: int = 8) -> str:
    """Search the lab's memory: findings, observations and lessons from earlier work.

    Args:
        query: what to look for (keywords work best).
        project: project id; empty for this session's project (or, outside projects, the active
            protocol's memory).
        limit: maximum number of findings.
    """
    project = _project(project)
    try:
        return get_lab_memory(project).search(query, project=project, limit=limit)
    except Exception as exc:
        return f"Error: memory unavailable ({exc})."


def store_lab_memory(title: str, description: str, project: str = "", confidence: str = "medium",
                     evidence: str = "", data: str = "") -> str:
    """Store one durable finding or lesson in the lab's memory. Store results, not chat. Storing what
    the memory already holds confirms it; a new source on new data makes it stronger.

    Args:
        title: short name of the finding.
        description: the finding in one or two sentences, with its numbers.
        project: project id; empty for this session's project (or the active protocol outside projects).
        confidence: low, medium or high.
        evidence: what it rests on, separated by semicolons; the first is its source (a session, an
            experiment), then files, sample ids, PMIDs.
        data: the data it was measured on (data files, sample, batch or donor ids), separated by
            semicolons; a finding on data the memory has already seen it on is not a new confirmation.
    """
    project = _project(project)
    refs = tuple(r.strip() for r in evidence.split(";") if r.strip())
    items = tuple(r.strip() for r in data.split(";") if r.strip())
    try:
        return get_lab_memory(project).store(title, description, project=project, confidence=confidence,
                                             evidence=refs, data=items)
    except Exception as exc:
        return f"Error: memory unavailable ({exc})."


def compare_to_lab(sample: str, project: str = "", assay: str = "") -> str:
    """Place a measured sample in the lab's own history: for each metric, its percentile among the
    project's earlier samples of the same assay (overall and within each label group, e.g. by
    diabetes status), and the earlier samples it is most similar to, with their labels. The sample
    must be recorded first by the assay's script (e.g. data-analysis/scripts/perifusion_metrics.py
    --record).

    Args:
        sample: the sample id it was recorded under.
        project: project id; empty for this session's project.
        assay: the assay as recorded (e.g. "perifusion [baseline=5-20,...]"); empty for the sample's.
    """
    from labtools.projects import project_dir
    from memory.ledger import Ledger

    project = _project(project)
    path = project_dir(project) if project else None
    if path is None:
        return "Error: compare_to_lab needs a project (its ledger is the lab's history)."
    with Ledger(path) as ledger:
        return ledger.compare(sample, assay or None)


def sync_lab_memory(project: str) -> str:
    """Evolve a project's memory now: read the project's new desk sessions, merge repeated findings,
    flag contradictions, propose skill rules from findings confirmed by several sources, and rewrite
    the project's memory summary. It takes a few model calls; the desk also runs it on its own.

    Args:
        project: project id from list_projects.
    """
    from memory.consolidation import sync

    try:
        return sync(project)
    except Exception as exc:
        return f"Error: memory sync failed ({type(exc).__name__}: {exc})."


def capture_ar_session(stream_dir: str = "", project: str = "") -> str:
    """Add what happened at the bench in an AR session (steps, timing, deviations, adaptations, key
    frames) to a project's memory. Without a folder, lists the recorded AR sessions.

    Args:
        stream_dir: the session's stream_* folder (from the list); empty to list them.
        project: project id the session belonged to.
    """
    from pathlib import Path

    from labtools.execution import real_path
    from memory.consolidation import capture_ar_session as capture
    from utils.session_artifacts import data_root

    if not stream_dir:
        streams = sorted(data_root().glob("output/**/observer_vision/stream_*"), key=lambda p: p.stat().st_mtime)
        return "\n".join(f"- {p} ({len(list(p.glob('frame_*_analysis.json')))} frames)" for p in streams[-20:]) \
            or "No recorded AR sessions."
    folder = Path(real_path(stream_dir))
    if not folder.is_dir():
        return f"Error: no folder {stream_dir}."
    try:
        report = capture(project, folder)
    except Exception as exc:
        return f"Error: capture failed ({type(exc).__name__}: {exc})."
    return "\n".join(report) or "Nothing new to add (no frames, no such project, or already read)."


def main(argv: list[str] | None = None) -> None:
    from labtools.projects import project_dir
    from memory.findings import FindingStore
    from utils.session_artifacts import projects_root

    parser = argparse.ArgumentParser(prog="python -m labtools memory")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("sync", help="evolve a project's memory now")
    run.add_argument("project", nargs="?")
    run.add_argument("--all", action="store_true", help="every project")
    show = sub.add_parser("show", help="a project's findings and their latest changes")
    show.add_argument("project")
    ar = sub.add_parser("capture-ar", help="add an AR bench session (a stream_* folder) to a project")
    ar.add_argument("stream_dir")
    ar.add_argument("project")
    args = parser.parse_args(argv)
    if args.command == "capture-ar":
        print(capture_ar_session(args.stream_dir, args.project))
        return
    if args.command == "sync":
        names = sorted(p.parent.name for p in projects_root().glob("*/project.json")) if args.all else [args.project]
        for name in filter(None, names):
            print(sync_lab_memory(name))
        return
    path = project_dir(args.project)
    if path is None:
        sys.exit(f"No project {args.project}.")
    with FindingStore(path) as store:
        print(store.digest() or "No findings yet.")
        print("\nLatest changes:")
        for e in store.history(15):
            print(f"  {e['at']}  #{e['finding']} {e['action']}: {e['detail'] or ''}")
