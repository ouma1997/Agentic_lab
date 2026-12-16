"""Memory evolution for a project: capture, consolidate, distill (memory.findings stores the result).

    capture      read what happened in the project's sessions (desk session logs, MolAgent turns,
                 AR bench sessions as a timeline of steps, deviations and adaptations), all of it, in
                 parts of TRANSCRIPT_CHARS, and extract findings: the lab's own results with their
                 numbers and the data they were measured on, observations, lessons
    consolidate  compare similar findings: the same result merges, including a replicate in another
                 sample, donor or batch (so support counts the samples it held in); a contradiction
                 is flagged for the researcher
    distill      a finding confirmed by independent observations (other sessions, other data) is
                 checked against PubMed (the model writes the query) and becomes a proposed rule for
                 the project's skill (labtools.evolution); a researcher approves or rejects it

sync(project) runs all three and rewrites the project's MEMORY.md. The desk runs it every few
minutes (desk/plugin/index.js); `python -m labtools memory sync <project>` and the tool
sync_lab_memory run it on demand.

The model is models.yaml's "memory" role. Every step asks it for structured output through one
function, ask(schema, prompt) -> schema instance, which tests replace.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from memory.findings import FindingStore, overlap
from utils.desk_logs import session_logs

TRANSCRIPT_CHARS = 24000    # one extraction call reads a session in parts of this size
MIN_NEW_EVENTS = 4          # a session with fewer new events is left for the next sync
MAX_PAIRS = 12              # similar-finding pairs judged per consolidation
MIN_SUPPORT = 2             # independent observations before a finding is distilled into a rule


class Finding(BaseModel):
    title: str = Field(description="3-8 words")
    statement: str = Field(description="the result or lesson in one or two sentences, with its numbers")
    evidence: list[str] = Field(default_factory=list,
                                description="what it rests on: files, sample or run ids, measurements, quotes")
    data: list[str] = Field(default_factory=list,
                            description="the raw data the result was measured on: the input data file names, "
                                        "sample, run, batch, donor or image ids (not files the analysis wrote); "
                                        "empty for a lesson not measured on data")
    confidence: Literal["low", "medium", "high"] = "medium"
    same_as: int | None = Field(None, description="the number of the finding in memory that this repeats, if any")


class Findings(BaseModel):
    findings: list[Finding] = Field(default_factory=list)


class Relation(BaseModel):                         # reason before relation: the model decides after it
    pair: int
    reason: str = Field("", description="one short sentence")
    relation: Literal["same", "contradicts", "unrelated"]
    statement: str = Field("", description="for same: one statement that keeps what both say, each sample "
                                           "with its numbers")


class Relations(BaseModel):
    relations: list[Relation] = Field(default_factory=list)


class Rule(BaseModel):
    finding: int
    rule: str = Field("", description="one Markdown bullet for the skill; empty when it should not become a rule")
    rationale: str = ""


class Rules(BaseModel):
    rules: list[Rule] = Field(default_factory=list)


class Query(BaseModel):
    finding: int
    query: str = Field(description="a PubMed query: 2-4 key concepts joined by AND, synonyms in (a OR b)")


class Queries(BaseModel):
    queries: list[Query] = Field(default_factory=list)


Ask = Callable[[type[BaseModel], str], BaseModel]


def default_ask() -> Ask:
    from runtime.providers import model_for

    model = model_for("memory")

    def ask(schema, prompt):
        try:
            return model.with_structured_output(schema).invoke(prompt)
        except Exception:                    # a sampled answer can loop to the length limit: ask once more
            return model.with_structured_output(schema).invoke(prompt)
    return ask


# --- capture --------------------------------------------------------------------------------------

EXTRACT = """You keep the lab memory of the research project "{name}". From the work transcript
below, extract the findings worth remembering for future work in this project: the lab's own
experimental results with their numbers, observations, and lessons about what worked or failed at
the bench.

- Use only what tool results or the researcher report in the transcript; never add knowledge of
  your own. Skip chat, plans, protocol text that was only read, and textbook facts.
- The memory holds what this lab's own work showed. Skip facts that come only from papers, the
  literature or the web (search results), and problems of the software itself (tool errors,
  missing packages).
- Report each result once, as general as its evidence allows, with the run's numbers and the
  sample it was measured on (e.g. the donor, the cell line and passage, the batch or run), e.g.
  "Spontaneous differentiation rises sharply once wells reach full confluence (P21: 4% at 88% to
  17% at 100%)". Do not split one result into several findings.
- Skip findings the agent already stored in this transcript (store_lab_memory calls).
- When a result repeats a finding the memory already holds, even from another run, set same_as to
  that finding's number: the memory counts it as a confirmation.
- Give each finding the evidence it rests on, and in data the raw data it was measured on (input
  file names, sample, run, batch, donor or image ids; not files the analysis wrote), so a
  re-analysis of the same data is not counted as a new confirmation. At most {limit} findings; none is a fine answer.

The memory already holds:
{known}

Transcript ({source}{part}):
{transcript}"""


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(part.get("text", "") for part in content or [] if isinstance(part, dict)
                     and part.get("type") in (None, "text"))


def desk_transcript(rows: list[dict], after: int) -> tuple[str, int, int]:
    """(transcript of the events after seq `after`, last seq, number of new events)."""
    lines, last, count = [], after, 0
    for row in rows:
        seq = row.get("seq", -1)
        if seq <= after:
            continue
        last, count = max(last, seq), count + 1
        kind, data = row.get("type"), row.get("data") or {}
        message = data.get("message") or data
        if kind == "user/message" and not str(_text(data.get("content"))).startswith("<system-reminder>"):
            lines.append(f"RESEARCHER: {_text(data.get('content'))}")
        elif kind == "assistant/message" and _text(message.get("content")).strip():
            lines.append(f"AGENT: {_text(message.get('content'))}")
        elif kind == "tool/call":
            args = json.dumps(data.get("input") or data.get("arguments") or {}, ensure_ascii=False)
            lines.append(f"TOOL CALL {data.get('name') or data.get('toolName')}: {args[:400]}")
        elif kind == "tool/result":
            lines.append(f"TOOL RESULT: {_text(message.get('content'))[:1500]}")
    return "\n".join(lines), last, count


def parts(transcript: str, size: int | None = None) -> list[str]:
    """A transcript in consecutive parts of at most `size` characters, cut between lines where it can."""
    size, out, rest = size or TRANSCRIPT_CHARS, [], transcript
    while len(rest) > size:
        cut = rest.rfind("\n", 0, size)
        cut = cut if cut > 0 else size
        out.append(rest[:cut])
        rest = rest[cut:].lstrip("\n")
    return out + ([rest] if rest.strip() else [])


def stored_in(transcript: str) -> set[int]:
    """The findings the session itself stored or confirmed (store_lab_memory's replies)."""
    return {int(n) for n in re.findall(r"(?:Stored as finding|Matches finding) #(\d+)", transcript)}


def capture(store: FindingStore, name: str, transcript: str, source: str, ask: Ask, limit: int = 4) -> list[str]:
    """Extract findings from one transcript into the store, part by part, oldest first; returns one
    report line per finding. A finding the session already stored with store_lab_memory is not
    counted again: the agent's store and this capture are one observation."""
    report, pieces, own = [], parts(transcript), stored_in(transcript)
    for i, piece in enumerate(pieces, 1):
        known = "\n".join(f"#{f['id']}: {f['statement'][:300]}" for f in store.current()[:30]) or "(nothing yet)"
        part = f", part {i} of {len(pieces)}" if len(pieces) > 1 else ""
        result = ask(Findings, EXTRACT.format(name=name, limit=limit, known=known, source=source, part=part,
                                              transcript=piece))
        for f in result.findings[:limit]:
            repeated = store.get(f.same_as) if f.same_as else None
            target = repeated["id"] if repeated and repeated["status"] != "superseded" \
                else store.duplicate(f.title, f.statement)
            if target in own:
                report.append(f"skipped #{target}, stored in this session: {f.title}")
            elif target is not None:
                report.append(f"{store.confirm(target, f.evidence, source, f.data)} #{target}: {f.title}")
            else:
                finding, action = store.add(f.title, f.statement, f.evidence, f.confidence, source, f.data)
                report.append(f"{action} #{finding}: {f.title}")
    return report


def capture_desk_sessions(store: FindingStore, project: Path, name: str, ask: Ask) -> list[str]:
    """Extract findings from desk sessions working in the project folder, from where the last sync stopped."""
    report = []
    for log, rows in session_logs():
        cwd = Path(rows[0].get("cwd", ""))
        if not (cwd == project or project in cwd.parents):
            continue
        ref = f"desk session {rows[0].get('id', log.parent.name)}"
        transcript, last, count = desk_transcript(rows, store.read_upto(ref))
        if count < MIN_NEW_EVENTS:
            continue
        report += capture(store, name, transcript, ref, ask)
        store.mark_read(ref, last)
    return report


def conversation_transcript(messages: list) -> str:
    """A MolAgent conversation (LangChain messages) as a transcript."""
    lines = []
    for m in messages:
        kind, text = getattr(m, "type", ""), _text(getattr(m, "content", ""))
        if kind == "human":
            lines.append(f"RESEARCHER: {text}")
        elif kind == "ai":
            lines += [f"AGENT: {text}"] if text.strip() else []
            lines += [f"TOOL CALL {c['name']}: {json.dumps(c.get('args', {}), default=str)[:400]}"
                      for c in getattr(m, "tool_calls", None) or []]
        elif kind == "tool":
            lines.append(f"TOOL RESULT: {text[:1500]}")
    return "\n".join(lines)


def capture_conversation(project: str, messages: list, ask: Ask | None = None) -> list[str]:
    """Extract findings from the part of a MolAgent conversation not read yet into a project's memory."""
    from labtools.projects import _meta, project_dir

    path = project_dir(project)
    if path is None or not messages:
        return []
    ref = f"MolAgent conversation {getattr(messages[0], 'id', None) or 'unnamed'}"
    with FindingStore(path) as store:
        new = messages[store.read_upto(ref) + 1:]
        if len(new) < 2:
            return []
        report = capture(store, _meta(path)["name"], conversation_transcript(new), ref, ask or default_ask())
        store.mark_read(ref, len(messages) - 1)
        store.write_digest()
    return report


def ar_transcript(stream_dir: Path) -> tuple[str, int]:
    """An AR bench session (ObserverVision's frame_NNNN_analysis.json files) as a timeline: each step
    with when it began and how long it took, what was seen at each change, every distinct
    warning and adaptation, and key frames. Returns (timeline, number of frames)."""
    frames = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(stream_dir.glob("frame_*_analysis.json"))]
    lines, spans, last = [], {}, (None, None, None, None)
    for frame in frames:
        a, step, at = frame.get("analysis") or {}, frame.get("step"), str(frame.get("datetime", ""))[11:19]
        first, _ = spans.get(step, (at, at))
        spans[step] = (first, at)
        if (step, a.get("current_stage")) != last[:2]:
            lines.append(f"{at} step {step} ({a.get('current_stage') or '-'}): {a.get('description') or a.get('instruction', '')}")
        if a.get("warning") and a["warning"] != last[2]:
            lines.append(f"{at} DEVIATION at step {step}: {a['warning']}")
        if a.get("adaptation") and a["adaptation"] != last[3]:
            lines.append(f"{at} ADAPTATION at step {step}: {a['adaptation']}")
        if a.get("key_frame"):
            lines.append(f"{at} KEY FRAME at step {step}: {a.get('description', '')}")
        last = (step, a.get("current_stage"), a.get("warning"), a.get("adaptation"))
    timing = [f"step {s}: {first}-{end}" for s, (first, end) in spans.items()]
    return "Time per step: " + "; ".join(timing) + "\n" + "\n".join(lines), len(frames)


def capture_ar_session(project: str, stream_dir: Path, ask: Ask | None = None) -> list[str]:
    """Extract findings from an AR bench session (a stream_* folder) into a project's memory, once."""
    from labtools.projects import _meta, project_dir

    path = project_dir(project)
    timeline, frames = ar_transcript(stream_dir)
    if path is None or frames == 0:
        return []
    ref = f"AR session {stream_dir.parent.parent.name}/{stream_dir.name}"
    with FindingStore(path) as store:
        if store.read_upto(ref) >= frames - 1:
            return []                                   # already read
        report = capture(store, _meta(path)["name"], timeline, ref, ask or default_ask())
        store.mark_read(ref, frames - 1)
        store.write_digest()
    return report


# --- consolidate ----------------------------------------------------------------------------------

CONSOLIDATE = """You keep the lab memory of a research project. For each numbered pair of findings,
give a one-sentence reason, then decide how they relate:
- same: they state the same result: a repeat, a replicate run that agrees within run-to-run
  variation (e.g. a doubling time of 24.1 h in one run and 23.9 h in another), or the same result
  in another sample, donor or batch that agrees in direction and kind (e.g. KCl gave a transient
  insulin burst in two donors, at different peaks). It must be the same measurement under the
  same conditions: a result under another condition or treatment is unrelated, even in the same
  experiment, and so is one result against a finding that bundles several;
- contradicts: they disagree beyond run-to-run variation for the same system and conditions
  (findings measured on different samples or donors can differ without contradicting);
- unrelated: they are about different things or conditions, or differ between samples.
For same, write one statement that keeps everything true in both, naming each sample with its
numbers.

{pairs}"""


def consolidate(store: FindingStore, ask: Ask) -> list[str]:
    """Judge pairs of similar active findings; merge repeats and replicates, flag contradictions."""
    active = [f for f in store.current() if f["status"] == "active"]
    pairs, seen = [], set()
    for f in active:
        for g in store.search(f"{f['title']} {f['statement']}", 4):
            key = tuple(sorted((f["id"], g["id"])))
            if g["id"] != f["id"] and g["status"] == "active" and key not in seen and not store.judged(*key) \
                    and overlap(f["statement"], g["statement"]) >= 0.15:
                seen.add(key)
                pairs.append((f, g))
    pairs = pairs[:MAX_PAIRS]
    if not pairs:
        return []
    def line(f):
        data = store.data_of(f["id"])
        return f"#{f['id']}{'; measured on ' + data if data else ''}): {f['statement']}"
    listing = "\n\n".join(f"Pair {i}:\nA ({line(a)}\nB ({line(b)}" for i, (a, b) in enumerate(pairs))
    for a, b in pairs:
        store.mark_judged(a["id"], b["id"])         # judged once; again only if one of them changes
    report = []
    for r in ask(Relations, CONSOLIDATE.format(pairs=listing)).relations:
        if not 0 <= r.pair < len(pairs) or r.relation == "unrelated":
            continue
        a, b = (store.get(x["id"]) for x in pairs[r.pair])
        if a["status"] != "active" or b["status"] != "active":
            continue                                    # already merged by an earlier pair
        reason = r.reason[:300]
        if r.relation == "contradicts":
            store.contest(a["id"], b["id"], reason)
            report.append(f"contested #{a['id']} vs #{b['id']}: {reason}")
        else:
            keep, drop = (a, b) if (a["support"], a["id"]) >= (b["support"], b["id"]) else (b, a)
            store.merge(keep["id"], drop["id"], r.statement or None, f"{r.relation}: {reason}")
            report.append(f"merged #{drop['id']} into #{keep['id']} ({r.relation})")
    return report


# --- distill --------------------------------------------------------------------------------------

DISTILL = """You maintain the skill "{skill}" of a research lab. The findings below were confirmed by
independent observations in the lab's own work (other sessions, on other data). For each one, decide
whether it should become a rule in the skill: a rule changes what the lab does (a check, a
threshold, a step, a caution). Write the rule as one Markdown bullet in the skill's style (its date
and evidence are added to it). The rule may be no more general than its evidence: name the system it
was seen in (cell line, donor islets, stage) and do not turn a value seen in one system into a
threshold for another. Leave the rule empty when the skill already states this result or its
threshold, when nothing in the finding could change what the lab does, or when the finding is about
a system this skill does not cover. A researcher reviews every proposal, so when in doubt, propose.
In the rationale, say whether the literature listed under the finding supports it, contradicts it
or is silent, citing only those PMIDs.

The skill now:
{skill_text}

Findings:
{findings}"""

QUERY = """For each finding below, write one PubMed query that finds papers on the same result: 2-4
key concepts joined by AND, with synonyms in (a OR b), e.g. (iPSC OR "induced pluripotent") AND
confluence AND differentiation. No numbers, no lab ids.

{findings}"""


def literature(query: str, n: int = 3) -> list[str]:
    """PubMed hits for a query; when an AND of three or more concepts finds nothing, its first two
    (best effort: [] when PubMed is unreachable)."""
    try:
        from labtools.sources import _pubmed

        concepts = [c.strip() for c in query.split(" AND ") if c.strip()]
        hits = _pubmed(query, n) if concepts else []
        return hits or (_pubmed(" AND ".join(concepts[:2]), n) if len(concepts) > 2 else [])
    except Exception:
        return []


def distill(store: FindingStore, skill: str, ask: Ask) -> list[str]:
    """Propose skill rules from well-supported findings; a researcher reviews each proposal."""
    from labtools.evolution import propose_skill_update, skills_root

    skill_file = skills_root() / "projects" / skill / "SKILL.md"
    candidates = [f for f in store.current()
                  if f["status"] == "active" and f["support"] >= MIN_SUPPORT and not f["proposal"]]
    if not skill or not skill_file.is_file() or not candidates:
        return []
    queries = {q.finding: q.query for q in ask(Queries, QUERY.format(
        findings="\n".join(f"#{f['id']}: {f['statement']}" for f in candidates))).queries}
    listing = "\n".join(f"#{f['id']} (confirmed by {f['support']} independent observations; evidence: "
                        f"{'; '.join(f['evidence'][:5])}): {f['statement']}\n"
                        f"  Literature: {' / '.join(literature(queries.get(f['id'], ''))) or 'none found'}"
                        for f in candidates)
    prompt = DISTILL.format(skill=skill, skill_text=skill_file.read_text(encoding="utf-8"), findings=listing)
    report, eligible = [], {f["id"] for f in candidates}
    for r in ask(Rules, prompt).rules:
        if r.finding not in eligible or not r.rule.strip():
            continue
        eligible.discard(r.finding)
        finding = store.get(r.finding)
        evidence = [f"project memory #{finding['id']}", *finding["evidence"]]
        rule = f"{r.rule.strip()} ({date.today().isoformat()}; evidence: {'; '.join(evidence[:4])})"
        out = propose_skill_update(skill, r.rationale or finding["statement"], evidence, "", rule)
        match = re.search(r"Proposal (\S+) written", out)
        if match:
            store.set_proposal(finding["id"], match.group(1))
            report.append(f"proposed a rule for {skill} from #{finding['id']}: {match.group(1)}")
    for finding in eligible:                            # judged not to be a rule: not asked again
        store.set_proposal(finding, "declined")
        report.append(f"#{finding} is not a new rule for {skill}")
    return report


# --- the whole cycle ------------------------------------------------------------------------------

def sync(project: str, ask: Ask | None = None) -> str:
    """Capture new desk sessions, consolidate and distill a project's memory, then rewrite MEMORY.md."""
    from labtools.projects import _meta, project_dir

    path = project_dir(project)
    if path is None:
        return f"Error: no project {project}."
    meta, ask = _meta(path), ask or default_ask()
    with FindingStore(path) as store:
        report = capture_desk_sessions(store, path, meta["name"], ask)
        report += consolidate(store, ask)
        report += distill(store, meta.get("skill") or "", ask)
        store.write_digest()
        total = len(store.current())
    return f"Project {project} memory: {total} current findings." + "".join(f"\n- {line}" for line in report)
