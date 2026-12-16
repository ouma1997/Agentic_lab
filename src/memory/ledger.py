"""A project's measurement ledger: every sample's standard metrics, in projects/<id>/memory.sqlite.

Findings (memory.findings) hold what the lab learned in words; the ledger holds the numbers they
rest on, measured the same way every time, so a new sample can be placed in the lab's own history.
A skill script measures a sample and records it (e.g. data-analysis/scripts/perifusion_metrics.py
--record); nothing passes through the model. Each row keeps:
    sample    the sample's id (a donor, batch, well, run)
    assay     what was measured, with its method in brackets, e.g. "perifusion [baseline=5-20,...]";
              only rows of the same assay string are compared, so a change of method or windows
              starts a new reference instead of mixing incomparable numbers
    labels    what is known about the sample, e.g. status=T2D; a label learned later is added with
              label() and the reference by that label grows
    metrics   name -> value
reference() is the per-label summary written into the project's MEMORY.md; compare() places one
sample against all the others.
"""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime
from pathlib import Path
from statistics import median

SCHEMA = """
CREATE TABLE IF NOT EXISTS measurements (sample TEXT NOT NULL, assay TEXT NOT NULL, labels TEXT NOT NULL,
    metrics TEXT NOT NULL, source TEXT NOT NULL, recorded TEXT NOT NULL, PRIMARY KEY (sample, assay));
"""
NEIGHBOURS = 5


def _quantile(values: list[float], q: float) -> float:
    values = sorted(values)
    i = (len(values) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return values[lo] + (values[hi] - values[lo]) * (i - lo)


def _num(v) -> bool:
    """A finite number (a metric that could not be measured is stored as NaN)."""
    return isinstance(v, (int, float)) and math.isfinite(v)


def _fmt(x: float) -> str:
    return f"{x:.3g}" if abs(x) < 1000 else f"{x:.0f}"


class Ledger:
    def __init__(self, project_dir: Path):
        self.db = sqlite3.connect(Path(project_dir) / "memory.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def record(self, sample: str, assay: str, metrics: dict[str, float], labels: dict[str, str] | None = None,
               source: str = "") -> None:
        """Store (or replace) a sample's measurement; labels already known for it are kept."""
        old = self.get(sample, assay)
        merged = {**(old["labels"] if old else {}), **(labels or {})}
        self.db.execute("INSERT OR REPLACE INTO measurements VALUES (?, ?, ?, ?, ?, ?)",
                        (sample, assay, json.dumps(merged), json.dumps(metrics), source,
                         datetime.now().isoformat(timespec="seconds")))
        self.db.commit()

    def label(self, sample: str, labels: dict[str, str]) -> int:
        """Add what was learned about a sample later (e.g. its donor's diagnosis); returns rows changed."""
        rows = self.db.execute("SELECT assay, labels FROM measurements WHERE sample = ?", (sample,)).fetchall()
        for r in rows:
            self.db.execute("UPDATE measurements SET labels = ? WHERE sample = ? AND assay = ?",
                            (json.dumps({**json.loads(r["labels"]), **labels}), sample, r["assay"]))
        self.db.commit()
        return len(rows)

    def get(self, sample: str, assay: str | None = None) -> dict | None:
        query = "SELECT * FROM measurements WHERE sample = ?" + (" AND assay = ?" if assay else "")
        row = self.db.execute(query, (sample, assay) if assay else (sample,)).fetchone()
        return self._row(row) if row else None

    def rows(self, assay: str) -> list[dict]:
        return [self._row(r) for r in self.db.execute("SELECT * FROM measurements WHERE assay = ? ORDER BY recorded",
                                                      (assay,))]

    def assays(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT DISTINCT assay FROM measurements ORDER BY assay")]

    @staticmethod
    def _row(row) -> dict:
        return {**dict(row), "labels": json.loads(row["labels"]), "metrics": json.loads(row["metrics"])}

    # --- the lab's reference -------------------------------------------------------------------------

    def reference(self, assay: str, by: str | None = None) -> str:
        """Median [interquartile range] of every metric, overall and per value of label `by` (the
        label most samples have, if not given)."""
        rows = self.rows(assay)
        if not rows:
            return ""
        by = by or max({k for r in rows for k in r["labels"]}, key=lambda k: sum(k in r["labels"] for r in rows),
                       default=None)
        groups = {"all": rows}
        if by:
            for value in sorted({r["labels"].get(by) for r in rows if r["labels"].get(by)}):
                groups[f"{by}={value}"] = [r for r in rows if r["labels"].get(by) == value]
        metrics = list(rows[0]["metrics"])
        head = "| metric | " + " | ".join(f"{g} (n={len(v)})" for g, v in groups.items()) + " |"
        lines = [head, "|---" * (len(groups) + 1) + "|"]
        for m in metrics:
            cells = []
            for members in groups.values():
                values = [r["metrics"][m] for r in members if _num(r["metrics"].get(m))]
                cells.append(f"{_fmt(median(values))} [{_fmt(_quantile(values, .25))}-{_fmt(_quantile(values, .75))}]"
                             if values else "-")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        return f"Lab reference, {assay}: median [interquartile range]\n" + "\n".join(lines)

    def compare(self, sample: str, assay: str | None = None) -> str:
        """Place one recorded sample in the lab's history of the same assay: its percentile among all
        other samples and within each label group, and its nearest samples with their labels."""
        me = self.get(sample, assay)
        if me is None:
            return f"Error: no measurement of {sample}" + (f" for {assay}" if assay else "") + \
                   ". Record it first with the assay's script (--record)."
        others = [r for r in self.rows(me["assay"]) if r["sample"] != sample]
        if len(others) < 3:
            held = [f"{a} (n={len(self.rows(a))})" for a in self.assays() if a != me["assay"]]
            return (f"Only {len(others)} other samples of {me['assay']} in the lab's ledger: too few to compare."
                    + (" The ledger holds: " + "; ".join(held) + ". Measure again with the same method or "
                       "windows as one of those to compare." if held else ""))
        by = max({k for r in others for k in r["labels"]}, key=lambda k: sum(k in r["labels"] for r in others),
                 default=None)
        groups = sorted({r["labels"][by] for r in others if r["labels"].get(by)}) if by else []
        lines = [f"{sample} against {len(others)} earlier samples of {me['assay']}"
                 + (f" (by {by}: " + ", ".join(f"{g} n={sum(r['labels'].get(by) == g for r in others)}"
                                                 for g in groups) + ")" if by else "") + ".",
                 "| metric | this sample | percentile, all | " + " | ".join(f"median {g} (its percentile there)"
                                                                       for g in groups) + " |",
                 "|---|---|---|" + "---|" * len(groups)]
        usable = []
        for m, x in me["metrics"].items():
            if not _num(x):
                continue
            values = [r["metrics"][m] for r in others if _num(r["metrics"].get(m))]
            if not values:
                continue
            usable.append(m)
            pct = lambda vs: 100 * sum(v < x for v in vs) / len(vs)
            cells = []
            for g in groups:
                vs = [r["metrics"][m] for r in others if r["labels"].get(by) == g
                      and _num(r["metrics"].get(m))]
                cells.append(f"{_fmt(median(vs))} ({pct(vs):.0f})" if vs else "-")
            lines.append(f"| {m} | {_fmt(x)} | {pct(values):.0f} | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append(f"Nearest earlier samples (all {len(usable)} metrics, each scaled by the lab's spread):")
        for r, d in self._nearest(me, others, usable):
            labels = ", ".join(f"{k}={v}" for k, v in r["labels"].items()) or "no labels"
            lines.append(f"- {r['sample']} ({labels}): distance {d:.2f}")
        return "\n".join(lines)

    @staticmethod
    def _nearest(me: dict, others: list[dict], metrics: list[str]) -> list[tuple[dict, float]]:
        def t(v):                                         # signed log: secretion data are right-skewed
            return math.copysign(math.log1p(abs(v)), v)
        scale = {}
        for m in metrics:
            vs = [t(r["metrics"][m]) for r in others if _num(r["metrics"].get(m))]
            mu = sum(vs) / len(vs)
            scale[m] = (mu, (sum((v - mu) ** 2 for v in vs) / max(len(vs) - 1, 1)) ** 0.5 or 1.0)
        def distance(r):
            ds = [((t(me["metrics"][m]) - t(r["metrics"][m])) / scale[m][1]) ** 2 for m in metrics
                  if _num(r["metrics"].get(m))]
            return (sum(ds) / len(ds)) ** 0.5 if ds else float("inf")
        return sorted(((r, distance(r)) for r in others), key=lambda x: x[1])[:NEIGHBOURS]
