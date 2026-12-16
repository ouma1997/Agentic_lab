"""A project's memory: findings with their evidence and their history, in projects/<id>/memory.sqlite.

A finding is one durable result or lesson ("Folded stage-2 clusters fail stage 3"), with:
    evidence      references that support it: sessions, files, PMIDs, sample ids
    observations  each time a source (a session, a note) reported it, with the data it was measured on
                  (data files, sample, batch or donor ids), when known
    support       how many independent observations it has: an observation counts when it comes from
                  a new source and shares no data with an earlier one (once a finding rests on named
                  data files, only an observation naming other files counts), so re-reading a session,
                  re-analysing the same data in another session, or the same session stored by the
                  agent and captured later never inflates a finding
    confidence    low, medium or high
    status        active, contested (another finding contradicts it) or superseded (merged away)
    proposal      the skill proposal it was distilled into, or "declined" when it should not become a rule

Every change is an event, so how the memory evolved stays readable. Storing a near-duplicate of an
active finding confirms that finding instead of adding a copy. Search is SQLite FTS5 (BM25).
digest() is the summary written to the project's MEMORY.md, which every session in the project
sees (labtools.projects.persona). This module stores; memory.consolidation decides what to merge.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS findings (
    id INTEGER PRIMARY KEY, title TEXT NOT NULL, statement TEXT NOT NULL,
    confidence TEXT NOT NULL DEFAULT 'medium', status TEXT NOT NULL DEFAULT 'active',
    support INTEGER NOT NULL DEFAULT 1, superseded_by INTEGER, proposal TEXT,
    created TEXT NOT NULL, updated TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS evidence (finding INTEGER NOT NULL, ref TEXT NOT NULL, added TEXT NOT NULL,
    UNIQUE (finding, ref));
CREATE TABLE IF NOT EXISTS observations (finding INTEGER NOT NULL, source TEXT NOT NULL,
    data TEXT NOT NULL DEFAULT '', added TEXT NOT NULL, UNIQUE (finding, source, data));
CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, finding INTEGER, action TEXT NOT NULL,
    detail TEXT, at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sources (ref TEXT PRIMARY KEY, upto INTEGER NOT NULL, at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS judged (a INTEGER NOT NULL, b INTEGER NOT NULL, PRIMARY KEY (a, b));
CREATE VIRTUAL TABLE IF NOT EXISTS findings_fts USING fts5(title, statement, content='findings',
    content_rowid='id');
CREATE TRIGGER IF NOT EXISTS findings_ai AFTER INSERT ON findings BEGIN
    INSERT INTO findings_fts(rowid, title, statement) VALUES (new.id, new.title, new.statement); END;
CREATE TRIGGER IF NOT EXISTS findings_au AFTER UPDATE OF title, statement ON findings BEGIN
    INSERT INTO findings_fts(findings_fts, rowid, title, statement) VALUES ('delete', old.id, old.title, old.statement);
    INSERT INTO findings_fts(rowid, title, statement) VALUES (new.id, new.title, new.statement); END;
"""
CONFIDENCE = {"low": 0, "medium": 1, "high": 2}
DUPLICATE = 0.6          # word overlap (Jaccard) above which a new finding confirms an old one
RELATED = 0.25           # ... above which it may say the same in other words (the memory sync decides)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9.+/-]*", text.lower()) if len(w) > 2}


def overlap(a: str, b: str) -> float:
    left, right = _words(a), _words(b)
    return len(left & right) / len(left | right) if left and right else 0.0


FILE_NAME = re.compile(r"[\w.+-]+\.[A-Za-z][A-Za-z0-9]{1,4}\b")


def data_key(items) -> str:
    """The data an observation rests on, comparable across sessions, lower case, sorted. Items are
    split at commas and semicolons and a 'label:' prefix is dropped. If they name files, only the
    file names count (no folders, no notes such as time windows, which every run shares); otherwise
    the ids do. '/tmp/x/S0C.tif', 'images: s0c.tif, s1c.tif' and 's0c.tif (t 20-160 min)' all name
    s0c.tif."""
    parts = [re.sub(r"^[\w ]{1,20}:\s*", "", p.strip()) for i in items or () for p in re.split(r"[;,]", str(i))]
    files = {f.lower() for p in parts for f in FILE_NAME.findall(re.split(r"[\\/]", p)[-1])}
    names = files or {re.split(r"[\\/]", p)[-1].strip().lower() for p in parts}
    return "; ".join(sorted(n for n in names if n))


def independent(observations: list[tuple[str, str]]) -> int:
    """How many of (source, data key) observations, in order, are independent: from a new source and
    sharing no data with an earlier observation. Once any observation names data files, only
    observations naming other files count: one that names none cannot show it is independent."""
    def files(items):
        return {i for i in items if FILE_NAME.fullmatch(i)}

    rows = [(source, set(filter(None, data.split("; ")))) for source, data in observations]
    by_file = any(files(items) for _, items in rows)
    count, sources, seen = 0, set(), set()
    for source, items in rows:
        items = files(items) if by_file else items
        count += source not in sources and bool(items or not by_file) and not (items & seen)
        sources.add(source)
        seen |= items
    return count


class FindingStore:
    def __init__(self, project_dir: Path):
        self.dir = Path(project_dir)
        self.db = sqlite3.connect(self.dir / "memory.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # --- reading ----------------------------------------------------------------------------------

    def get(self, finding: int) -> dict | None:
        row = self.db.execute("SELECT * FROM findings WHERE id = ?", (finding,)).fetchone()
        if row is None:
            return None
        refs = [r["ref"] for r in
                self.db.execute("SELECT ref FROM evidence WHERE finding = ? ORDER BY rowid", (finding,))]   # source first
        return {**dict(row), "evidence": refs}

    def current(self) -> list[dict]:
        """Active and contested findings, strongest first."""
        rows = self.db.execute("SELECT id FROM findings WHERE status != 'superseded'").fetchall()
        findings = [self.get(r["id"]) for r in rows]
        return sorted(findings, key=lambda f: (f["status"] == "active", CONFIDENCE.get(f["confidence"], 1),
                                               f["support"], f["updated"]), reverse=True)

    def search(self, query: str, limit: int = 8) -> list[dict]:
        """Best BM25 matches among current findings; the strongest findings for an empty query."""
        words = re.findall(r"\w+", query)
        if not words:
            return self.current()[:limit]
        match = " OR ".join(f'"{w}"' for w in words)        # quoted: no FTS5 syntax from the query
        rows = self.db.execute(
            "SELECT f.id FROM findings_fts JOIN findings f ON f.id = findings_fts.rowid "
            "WHERE findings_fts MATCH ? AND f.status != 'superseded' ORDER BY bm25(findings_fts) LIMIT ?",
            (match, limit)).fetchall()
        return [self.get(r["id"]) for r in rows]

    def history(self, limit: int = 50) -> list[dict]:
        rows = self.db.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    # --- writing ----------------------------------------------------------------------------------

    def _event(self, finding: int | None, action: str, detail: str = "") -> None:
        self.db.execute("INSERT INTO events (finding, action, detail, at) VALUES (?, ?, ?, ?)",
                        (finding, action, detail, _now()))

    def _add_evidence(self, finding: int, refs: list[str]) -> None:
        for ref in (r.strip() for r in refs):
            if ref:
                self.db.execute("INSERT OR IGNORE INTO evidence VALUES (?, ?, ?)", (finding, ref, _now()))

    def _observe(self, finding: int, source: str, data) -> int:
        """Record that `source` reported the finding (on `data`, if known); returns the new support."""
        self.db.execute("INSERT OR IGNORE INTO observations VALUES (?, ?, ?, ?)",
                        (finding, source, data_key(data), _now()))
        return self._recount(finding)

    def _recount(self, finding: int) -> int:
        rows = self.db.execute("SELECT source, data FROM observations WHERE finding = ? ORDER BY rowid",
                               (finding,)).fetchall()
        support = max(1, independent([(r["source"], r["data"]) for r in rows]))
        self.db.execute("UPDATE findings SET support = ?, updated = ? WHERE id = ?", (support, _now(), finding))
        return support

    def add(self, title: str, statement: str, evidence: list[str], confidence: str = "medium",
            source: str = "agent note", data: list[str] = ()) -> tuple[int, str]:
        """Store a finding seen in `source` (a session or note) on `data` (files, sample, batch or donor
        ids, if known), or confirm the active finding it repeats.
        Returns (id, 'created' | 'confirmed' | 'repeated')."""
        confidence = confidence if confidence in CONFIDENCE else "medium"
        same = self.duplicate(title, statement)
        if same is not None:
            return same, self.confirm(same, evidence, source, data)
        now = _now()
        finding = self.db.execute(
            "INSERT INTO findings (title, statement, confidence, created, updated) VALUES (?, ?, ?, ?, ?)",
            (title.strip(), statement.strip(), confidence, now, now)).lastrowid
        self._add_evidence(finding, [source, *evidence, *data])
        self._observe(finding, source, data)
        self._event(finding, "created", source)
        self.db.commit()
        return finding, "created"

    def duplicate(self, title: str, statement: str) -> int | None:
        """The active finding this one repeats nearly word for word, if any."""
        for f in self.search(f"{title} {statement}", 5):
            if f["status"] == "active" and overlap(f"{title} {statement}", f"{f['title']} {f['statement']}") >= DUPLICATE:
                return f["id"]
        return None

    def data_of(self, finding: int) -> str:
        """Every data name the finding's observations rest on."""
        names = {n for (data,) in self.db.execute("SELECT data FROM observations WHERE finding = ?", (finding,))
                 for n in data.split("; ") if n}
        return "; ".join(sorted(names))

    def confirm(self, finding: int, evidence: list[str], source: str, data: list[str] = ()) -> str:
        """The finding was reported again. It gains support only when the report is independent: from a
        new source, on data not seen before. Returns 'confirmed' or 'repeated'."""
        before = self.get(finding)["support"]
        self._add_evidence(finding, [source, *evidence, *data])
        action = "confirmed" if self._observe(finding, source, data) > before else "repeated"
        self._event(finding, action, source)
        self.db.commit()
        return action

    def merge(self, keep: int, drop: int, statement: str | None = None, reason: str = "") -> None:
        """`drop` repeats or is refined by `keep`: its evidence and observations move to `keep`."""
        dropped = self.get(drop)
        if dropped is None or keep == drop:
            return
        self._add_evidence(keep, dropped["evidence"])
        self.db.execute("INSERT OR IGNORE INTO observations SELECT ?, source, data, added FROM observations "
                        "WHERE finding = ? ORDER BY rowid", (keep, drop))
        self._recount(keep)
        self.db.execute("UPDATE findings SET updated = ?, statement = COALESCE(?, statement) WHERE id = ?",
                        (_now(), statement, keep))
        self.db.execute("UPDATE findings SET status = 'superseded', superseded_by = ?, updated = ? WHERE id = ?",
                        (keep, _now(), drop))
        self.db.execute("DELETE FROM judged WHERE a = ? OR b = ?", (keep, keep))    # its statement changed
        self._event(keep, "merged", f"#{drop}: {reason}")
        self.db.commit()

    def contest(self, a: int, b: int, reason: str) -> None:
        """Two findings contradict each other: both are flagged for the researcher."""
        for finding, other in ((a, b), (b, a)):
            self.db.execute("UPDATE findings SET status = 'contested', updated = ? WHERE id = ?", (_now(), finding))
            self._event(finding, "contested", f"#{other}: {reason}")
        self.db.commit()

    def set_proposal(self, finding: int, proposal: str) -> None:
        self.db.execute("UPDATE findings SET proposal = ?, updated = ? WHERE id = ?", (proposal, _now(), finding))
        self._event(finding, "proposed", proposal)
        self.db.commit()

    # --- what consolidation already did (memory.consolidation) ---------------------------------------

    def judged(self, a: int, b: int) -> bool:
        row = self.db.execute("SELECT 1 FROM judged WHERE a = ? AND b = ?", (min(a, b), max(a, b))).fetchone()
        return row is not None

    def mark_judged(self, a: int, b: int) -> None:
        self.db.execute("INSERT OR IGNORE INTO judged VALUES (?, ?)", (min(a, b), max(a, b)))
        self.db.commit()

    def read_upto(self, ref: str) -> int:
        row = self.db.execute("SELECT upto FROM sources WHERE ref = ?", (ref,)).fetchone()
        return row["upto"] if row else -1

    def mark_read(self, ref: str, upto: int) -> None:
        self.db.execute("INSERT OR REPLACE INTO sources VALUES (?, ?, ?)", (ref, upto, _now()))
        self.db.commit()

    # --- the digest every session sees ---------------------------------------------------------------

    def digest(self, limit: int = 15) -> str:
        lines = []
        for f in self.current()[:limit]:
            flag = " CONTESTED: another finding contradicts it." if f["status"] == "contested" else ""
            refs = "; ".join(r[:80] for r in f["evidence"][:4]) + (" ..." if len(f["evidence"]) > 4 else "")
            lines.append(f"- {f['statement']} [#{f['id']}; {f['confidence']}; confirmed {f['support']}x"
                         f"{'; evidence: ' + refs if refs else ''}]{flag}")
        return "\n".join(lines)

    def write_digest(self) -> Path:
        """MEMORY.md: the strongest findings, then the lab's reference ranges from the ledger."""
        from memory.ledger import Ledger

        with Ledger(self.dir) as ledger:
            references = [ledger.reference(a) for a in ledger.assays()]
        path = self.dir / "MEMORY.md"
        path.write_text("\n\n".join(filter(None, [self.digest(), *references])) + "\n", encoding="utf-8")
        return path
