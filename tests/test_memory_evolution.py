"""Project memory: findings (memory.findings) and their evolution (memory.consolidation).

The model is replaced by a scripted `ask`, so every step is deterministic and offline.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import zstandard
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from labtools import evolution, projects
from memory import consolidation
from memory.consolidation import Findings, Queries, Query, Relations, Rules
from memory.findings import FindingStore, data_key


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project linked to a scratch copy of a project skill, and a scratch desk home."""
    skills = tmp_path / "skills"
    (skills / "projects" / "qc").mkdir(parents=True)
    (skills / "projects" / "qc" / "SKILL.md").write_text("---\nname: qc\ndescription: QC.\n---\n\n- Count clusters.\n")
    monkeypatch.setenv("AGENTIC_LAB_SKILLS_ROOT", str(skills))
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "dsh"))
    monkeypatch.setattr(consolidation, "literature", lambda query, n=3: [])          # offline
    name = f"Evolution {tmp_path.name}"
    projects.create_project(name, protocol="# QC\n\n1. Count.", skill="qc")
    return projects.project_dir(name.lower().replace(" ", "-").replace("_", "-"))


def scripted(*answers):
    """An ask() that returns the scripted answers in order and records the prompts."""
    queue, prompts = list(answers), []

    def ask(schema, prompt):
        prompts.append(prompt)
        answer = queue.pop(0)
        assert isinstance(answer, schema), (schema, answer)
        return answer
    ask.prompts = prompts
    return ask


def finding(title, statement, evidence=(), confidence="medium"):
    return consolidation.Finding(title=title, statement=statement, evidence=list(evidence), confidence=confidence)


def desk_log(home, project_dir, session, events):
    """Write a dsh session log (zstd JSON lines) for a session working in project_dir."""
    folder = home / "sessions" / "x" / f"session-{session}"
    folder.mkdir(parents=True)
    rows = [{"type": "session", "id": f"session-{session}", "cwd": str(project_dir)}]
    rows += [{"seq": i, **event} for i, event in enumerate(events)]
    data = "\n".join(json.dumps(r) for r in rows).encode()
    (folder / "session.v4.jsonl.zstd").write_bytes(zstandard.ZstdCompressor().compress(data))


def turn(question, result, answer):
    return [{"type": "user/message", "data": {"content": [{"type": "text", "text": question}]}},
            {"type": "tool/call", "data": {"name": "run_skill_script", "input": {"script": "measure.py"}}},
            {"type": "tool/result", "data": {"message": {"content": [{"type": "text", "text": result}]}}},
            {"type": "assistant/message", "data": {"message": {"content": [{"type": "text", "text": answer}]}}}]


def test_merge_contest_and_the_digest(project):
    with FindingStore(project) as store:
        a, _ = store.add("Compact clusters pass", "Compact clusters reach stage 3.", [], "high", "run 1")
        b, _ = store.add("Size predicts outcome", "Clusters of 150-300 um reach stage 3.", ["fig.png"], "medium", "run 2")
        c, _ = store.add("Large clusters fine", "Clusters above 300 um reach stage 3 normally.", [], "low", "run 3")
        store.merge(a, b, "Compact clusters of 150-300 um reach stage 3.", "refines")
        store.contest(a, c, "300 um threshold")
        kept, merged = store.get(a), store.get(b)
        assert kept["support"] == 2 and set(kept["evidence"]) >= {"run 1", "run 2", "fig.png"}
        assert merged["status"] == "superseded" and merged["superseded_by"] == a
        assert [f["id"] for f in store.search("stage 3 clusters")] == [a, c] or {f["id"] for f in store.search("stage")} == {a, c}
        digest = store.digest()
        assert "150-300 um reach stage 3" in digest and "CONTESTED" in digest
        assert [e["action"] for e in store.history()][:2] == ["contested", "contested"]


def test_sync_reads_new_desk_sessions_once_then_consolidates_and_distills(project, tmp_path):
    home = tmp_path / "dsh"
    desk_log(home, project, "a", turn("Measure run S2-0412", "S/V 0.05 in folded clusters", "Folded clusters: S/V 0.05."))
    desk_log(home, project, "b", turn("Measure run S2-0426", "S/V 0.045 folded", "Folded again: S/V 0.045."))
    desk_log(home, tmp_path / "elsewhere", "c", turn("Unrelated", "x", "y"))      # another folder: ignored
    ask = scripted(
        Findings(findings=[finding("Folded clusters have high S/V", "Folded stage-2 clusters have S/V above 0.04 per um.",
                                   ["S2-0412"], "high")]),
        Findings(findings=[finding("Folded clusters show high S/V", "Folded clusters have S/V above 0.04 per um again.",
                                   ["S2-0426"])]),
        Queries(queries=[Query(finding=1, query="folded AND aggregates")]),
        Rules(rules=[consolidation.Rule(finding=1, rule="- Flag stage-2 clusters with S/V > 0.04 per um (memory #1).",
                                        rationale="Seen in two runs.")]),
    )
    report = consolidation.sync(project.name, ask)
    assert "Unrelated" not in "".join(ask.prompts)
    assert "created #1" in report and "confirmed #1" in report and "proposed a rule for qc from #1" in report
    with FindingStore(project) as store:
        f = store.get(1)
        assert f["support"] == 2 and f["proposal"].startswith("qc_")
    proposal = json.loads(next(evolution.proposals_root().glob(f"{f['proposal']}.json")).read_text())
    assert "S/V > 0.04" in proposal["diff"] and "project memory #1" in proposal["evidence"]
    assert "; evidence: project memory #1; " in proposal["diff"]                   # every rule dated and sourced
    assert (project / "MEMORY.md").read_text().startswith("- Folded stage-2 clusters have S/V")

    quiet = scripted()                                   # nothing new to read, nothing left to distill
    assert consolidation.sync(project.name, quiet).startswith(f"Project {project.name} memory: 1 current")
    assert len(quiet.prompts) == 0


def test_consolidation_merges_repeats_and_flags_contradictions(project):
    with FindingStore(project) as store:
        a, _ = store.add("Medium change daily", "Daily medium change keeps clusters compact.", [], "medium", "run 1")
        b, _ = store.add("Daily feeding compacts", "Feeding every day keeps the clusters compact.", [], "medium", "run 2")
        c, _ = store.add("Feeding frequency irrelevant", "Feeding every day does not change cluster compaction.", [], "low", "run 3")
        pairs_seen = []

        def ask(schema, prompt):
            pairs_seen.append(prompt)
            listing = prompt.split("\n\n", 1)[1]
            relations = []
            for i, block in enumerate(listing.split("\n\nPair ")):
                ids = {int(x) for x in __import__("re").findall(r"#(\d+)", block)}
                if ids == {a, b}:
                    relations.append({"pair": i, "relation": "same", "statement": "Daily feeding keeps clusters compact."})
                elif c in ids:
                    relations.append({"pair": i, "relation": "contradicts", "reason": "daily feeding effect"})
            return Relations.model_validate({"relations": relations})
        report = consolidation.consolidate(store, ask)
        assert any("merged" in line for line in report) and any("contested" in line for line in report)
        statuses = {f["id"]: f["status"] for f in (store.get(a), store.get(b), store.get(c))}
        assert sorted(statuses.values()) == ["contested", "contested", "superseded"]


def test_molagent_turns_in_a_project_feed_its_memory(project, monkeypatch):
    from core.session import new_session, use_session
    from memory import capture_interaction

    ask = scripted(Findings(findings=[finding("GSIS index 3.2", "Stage-7 clusters gave a stimulation index of 3.2.",
                                              ["gsis.csv"], "high")]))
    monkeypatch.setattr(consolidation, "default_ask", lambda: ask)
    messages = [HumanMessage(content="Analyse gsis.csv", id="m1"),
                AIMessage(content="", tool_calls=[{"name": "run_python", "args": {"code": "..."}, "id": "t1"}]),
                ToolMessage(content="SI = 3.2", tool_call_id="t1"), AIMessage(content="The SI is 3.2.")]
    with use_session(new_session(project=project.name)):
        assert capture_interaction(messages) is True
        assert capture_interaction(messages) is False             # nothing new in the conversation
    assert "TOOL RESULT: SI = 3.2" in ask.prompts[0]
    assert "stimulation index of 3.2" in (project / "MEMORY.md").read_text()


def test_extraction_marks_a_repeat_of_a_known_finding_as_a_confirmation(project):
    with FindingStore(project) as store:
        known, _ = store.add("Doubling time 24 h", "WTC-11 doubles every 24 h at 0-72 h (P21).", [], "high", "desk session a")
        result = Findings(findings=[consolidation.Finding(title="P22 doubling", statement="P22 doubled every 24.0 h.",
                                                          evidence=["run_P22.csv"], same_as=known)])
        report = consolidation.capture(store, "Evolution", "TOOL RESULT: 24.0 h", "desk session b",
                                       scripted(result))
        assert report == [f"confirmed #{known}: P22 doubling"]
        assert store.get(known)["support"] == 2 and "run_P22.csv" in store.get(known)["evidence"]
        assert len(store.current()) == 1


def test_distilling_searches_pubmed_with_the_models_query_and_shows_the_result(project, monkeypatch):
    """The words of a finding, ORed, found unrelated papers; the model writes the query instead."""
    monkeypatch.setattr(consolidation, "literature",
                        lambda query, n=3: [f"PMID 31000001 | 2020 | Dev Cell | On {query}"])
    with FindingStore(project) as store:
        store.add("Folded clusters fail", "Folded clusters fail stage 3.", [], "high", "run 1")
        store.add("Folded clusters fail", "Folded clusters fail stage 3.", [], "high", "run 2")
        ask = scripted(Queries(queries=[Query(finding=1, query="(organoid OR aggregate) AND folding")]),
                       Rules(rules=[]))
        assert consolidation.distill(store, "qc", ask) == ["#1 is not a new rule for qc"]
    assert "#1: Folded clusters fail stage 3." in ask.prompts[0]
    assert "Literature: PMID 31000001 | 2020 | Dev Cell | On (organoid OR aggregate) AND folding" in ask.prompts[1]
    assert "no more general than its evidence" in ask.prompts[1]


def test_a_pubmed_query_that_finds_nothing_is_broadened_to_its_first_two_concepts(monkeypatch):
    from labtools import sources

    queries = []
    monkeypatch.setattr(sources, "_pubmed", lambda query, n: queries.append(query) or [])
    assert consolidation.literature("iPSC AND (passage OR timing) AND confluence threshold") == []
    assert queries == ["iPSC AND (passage OR timing) AND confluence threshold", "iPSC AND (passage OR timing)"]


def test_a_replicate_in_another_donor_merges_and_counts_both_donors(project):
    with FindingStore(project) as store:
        a, _ = store.add("KCl insulin burst", "S01: KCl gave a transient insulin burst (peak 3.1).", [],
                         "high", "chat a", ["S01_trace.csv"])
        b, _ = store.add("Depolarization spike", "S05: depolarizing with KCl spiked insulin to 4.2.", [],
                         "high", "chat b", ["S05_trace.csv"])
        ask = scripted(Relations.model_validate({"relations": [{"pair": 0, "relation": "same", "statement":
                       "KCl gives a transient insulin burst (S01 peak 3.1; S05 peak 4.2)."}]}))
        assert consolidation.consolidate(store, ask)[0].startswith("merged")
        assert "measured on s01_trace.csv" in ask.prompts[0]
        assert max(store.get(a)["support"], store.get(b)["support"]) == 2


def test_reanalysing_the_same_data_in_another_session_is_not_a_confirmation(project):
    """Support counts independent observations: a new session on new data, not every session."""
    with FindingStore(project) as store:
        f, _ = store.add("Biphasic GSIS", "Islets gave a biphasic insulin response.", [], "high", "chat a",
                         ["/tmp/upload/S01_trace.csv"])
        assert store.confirm(f, [], "chat b", ["S01_Trace.csv"]) == "repeated"      # same file
        assert store.confirm(f, [], "chat a", ["S02_trace.csv"]) == "repeated"      # same session
        assert store.get(f)["support"] == 1
        assert store.confirm(f, [], "chat c", ["S02_trace.csv"]) == "repeated"      # seen in chat a
        assert store.confirm(f, [], "chat e", ["S03_trace.csv"]) == "confirmed"
        assert store.get(f)["support"] == 2
        assert store.confirm(f, [], "chat d") == "repeated"           # names no data: cannot show independence
        assert store.get(f)["support"] == 2
        assert store.confirm(f, [], "chat g", ["areas.json; images: x.tif, S03_trace.csv"]) == "repeated"
    assert data_key(["areas.json; images: /up/S0C.tif, s1c.tif", "run: S2-0412"]) == "areas.json; s0c.tif; s1c.tif"
    assert data_key(["S01 run; S01_trace.csv (t=141-160 min)"]) == "s01_trace.csv"
    assert data_key(["run: S2-0412", "batch 7"]) == "batch 7; s2-0412"            # no files: the ids


def test_capture_does_not_count_again_what_the_session_stored_itself(project):
    """The agent's store_lab_memory call and the later capture of the same session are one observation."""
    with FindingStore(project) as store:
        known, _ = store.add("KCl burst", "KCl gave an insulin burst (S01).", [], "high", "S01 run")
        transcript = ("TOOL CALL store_lab_memory: {...}\nTOOL RESULT: Stored as finding #%d.\n"
                      "AGENT: KCl gave a burst." % known)
        result = Findings(findings=[consolidation.Finding(title="KCl burst again", statement="KCl burst.",
                                                          data=["S01_trace.csv"], same_as=known)])
        report = consolidation.capture(store, "Evolution", transcript, "MolAgent conversation x", scripted(result))
        assert report == [f"skipped #{known}, stored in this session: KCl burst again"]
        assert store.get(known)["support"] == 1


def test_an_observation_naming_no_file_cannot_confirm_a_finding_measured_on_files(project):
    """The same session, captured with its data described rather than named, is not a second observation."""
    with FindingStore(project) as store:
        f, _ = store.add("Glucagon not suppressed", "S04: glucagon rose with glucose.", [], "high",
                         "agent note", ["S04_trace.csv"])
        assert store.confirm(f, [], "MolAgent conversation x", ["high glucose (t81-100)"]) == "repeated"
        assert store.confirm(f, [], "MolAgent conversation y", ["S05_trace.csv"]) == "confirmed"
        assert store.data_of(f) == "high glucose (t81-100); s04_trace.csv; s05_trace.csv"


def test_merging_two_findings_on_the_same_data_counts_it_once(project):
    with FindingStore(project) as store:
        a, _ = store.add("KCl response", "KCl raised insulin to 3-4 ng/ml.", [], "high", "chat a", ["d1.csv"])
        b, _ = store.add("Depolarization works", "Depolarizing with KCl gave the top secretion.", [], "high",
                         "chat b", ["d1.csv"])
        c, _ = store.add("KCl response again", "On a second donor KCl again gave the peak.", [], "high", "chat c",
                         ["d2.csv"])
        store.merge(a, b, reason="same")
        assert store.get(a)["support"] == 1
        store.merge(a, c, reason="same")
        assert store.get(a)["support"] == 2


def test_a_long_session_is_read_in_parts_oldest_first(project, monkeypatch):
    """Reading only a session's last part lost its early results."""
    monkeypatch.setattr(consolidation, "TRANSCRIPT_CHARS", 120)
    transcript = "\n".join(f"TOOL RESULT: stage {i} mean diameter {400 + i} um" for i in range(9))
    assert "".join(consolidation.parts(transcript)).replace("\n", "") == transcript.replace("\n", "")
    ask = scripted(*[Findings(findings=[])] * len(consolidation.parts(transcript)))
    with FindingStore(project) as store:
        consolidation.capture(store, "Evolution", transcript, "chat a", ask)
    n = len(ask.prompts)
    assert n > 1 and f"part 1 of {n}" in ask.prompts[0]
    assert "stage 0 mean diameter 400" in ask.prompts[0] and "stage 8 mean diameter 408" in ask.prompts[-1]


def test_an_ar_bench_session_becomes_a_timeline_and_its_findings_enter_memory(project, tmp_path):
    stream = tmp_path / "session_x" / "observer_vision" / "stream_101500"
    stream.mkdir(parents=True)
    frames = [(1, "10:15:00", {"current_stage": "coating", "description": "Pipetting Matrigel."}),
              (1, "10:15:03", {"current_stage": "coating", "warning": "Plate tilted; coating uneven."}),
              (1, "10:15:06", {"current_stage": "coating", "warning": "Plate tilted; coating uneven."}),
              (2, "10:21:40", {"current_stage": "seeding", "adaptation": "Seed 20% more to offset loss.",
                               "key_frame": True, "description": "Cells added."})]
    for i, (step, at, analysis) in enumerate(frames, 1):
        (stream / f"frame_{i:04d}_analysis.json").write_text(
            json.dumps({"step": step, "datetime": f"2026-10-30T{at}", "analysis": analysis}))
    timeline, count = consolidation.ar_transcript(stream)
    assert count == 4 and "step 1: 10:15:00-10:15:06; step 2: 10:21:40-10:21:40" in timeline
    assert timeline.count("DEVIATION at step 1: Plate tilted") == 1                 # repeats collapse
    assert "ADAPTATION at step 2: Seed 20% more" in timeline and "KEY FRAME at step 2" in timeline
    ask = scripted(Findings(findings=[finding("Tilted plates coat unevenly", "Tilting the plate during "
                                              "Matrigel coating gave an uneven coat (AR 10:15).")]))
    report = consolidation.capture_ar_session(project.name, stream, ask)
    assert report == ["created #1: Tilted plates coat unevenly"]
    assert "AR session session_x/stream_101500" in FindingStore(project).get(1)["evidence"]
    assert consolidation.capture_ar_session(project.name, stream, scripted()) == []   # read once


# --- the measurement ledger (memory.ledger) --------------------------------------------------------

def _trace(path, scale=1.0, first=4.0):
    """A synthetic perifusion: baseline 1, a first-phase burst, a second phase, a KCl spike; laid out
    like a perifusion export: a stimulus column, a units row, an "undetectable" cell, glucagon beside it."""
    t = [5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 165, 170, 175]
    y = [1, 1, 1, 1, first, 2.5, 2, 2, 2, 2, 6, 3, 2]
    lines = ['Time (min),Stimulus,"Insulin Release,",Glucagon Release', ",,(ng/100 islets/min),(pg/100 islets/min)"]
    lines += [f"{a},G,{'undetectable' if a == 40 else b * scale},{50 / b}" for a, b in zip(t, y)]
    path.write_text("\n".join(lines) + "\n")
    return path


PHASES = "baseline=5-20,first=20-35,second=35-60,kcl=160-185"
OPTIONS = ["--columns", "3", "--analyte", "insulin", "--ratios", "si=first/baseline,first_of_kcl=first+/kcl+"]


def test_perifusion_metrics_are_recorded_by_the_script_and_placed_in_the_labs_history(project, tmp_path):
    import os
    import subprocess
    import sys

    from labtools.memory import compare_to_lab
    from memory.ledger import Ledger
    script = Path(__file__).resolve().parents[1] / "skills/topics/data-analysis/scripts/perifusion_metrics.py"
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}

    def run(*args):
        return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True,
                              cwd=tmp_path, env=env, timeout=120)
    for i, (scale, status) in enumerate([(1.0, "ND"), (1.2, "ND"), (0.9, "ND"), (0.4, "T2D"), (0.35, "T2D")]):
        done = run(_trace(tmp_path / f"d{i}.csv", scale), "--phases", PHASES, *OPTIONS, "--sample", f"D{i}",
                   "--record", "--project", project.name, "--labels", f"status={status}")
        assert done.returncode == 0, done.stderr
    metrics = json.loads((tmp_path / "D4_perifusion_metrics.json").read_text())["metrics"]
    assert metrics["baseline"] == 0.35 and metrics["first_peak"] == 1.4         # insulin only, scaled
    assert metrics["si"] == pytest.approx(metrics["first_mean"] / 0.35)
    assert metrics["first_of_kcl"] == pytest.approx((metrics["first_mean"] - 0.35) / (metrics["kcl_mean"] - 0.35))
    single = json.loads((tmp_path / "D0_perifusion_metrics.json").read_text())["metrics"]
    assert single["si"] == pytest.approx(metrics["si"]) and single["first_of_kcl"] == pytest.approx(metrics["first_of_kcl"])
    done = run(_trace(tmp_path / "new.csv", 0.38), "--phases", PHASES, *OPTIONS, "--sample", "NEW", "--record",
               "--project", project.name)
    assert "Recorded NEW" in done.stdout
    assert run(tmp_path / "new.csv", "--phases", "first=20-35").returncode != 0      # no baseline window
    assert "no phase 'g9'" in run(tmp_path / "new.csv", "--phases", PHASES, "--ratios", "x=g9/first").stderr
    assert "Error" in run(tmp_path / "gone.csv", "--phases", PHASES).stderr
    with use_project(project):
        out = compare_to_lab("NEW")
    assert "against 5 earlier samples" in out and "status: ND n=3, T2D n=2" in out
    nearest = out.split("Nearest earlier samples")[1]
    assert nearest.index("D4") < nearest.index("D0") and "status=T2D" in nearest.splitlines()[1]
    with Ledger(project) as ledger:
        assert ledger.label("NEW", {"status": "T2D"}) == 1                        # learned later
        assert "status=T2D (n=3)" in ledger.reference(ledger.assays()[0])
        ledger.record("OTHER", "perifusion [baseline=0-10]", {"baseline": 1.0})   # other windows: not mixed
        assert "Only 0 other samples" in ledger.compare("OTHER")
    with FindingStore(project) as store:
        store.write_digest()
    assert "Lab reference, perifusion insulin [baseline=5-20,first=20-35" in (project / "MEMORY.md").read_text()


def test_a_sheet_of_earlier_samples_becomes_the_ledger_measured_one_way(project, tmp_path):
    import os
    import subprocess
    import sys

    from memory.ledger import Ledger
    script = Path(__file__).resolve().parents[1] / "skills/topics/data-analysis/scripts/build_ledger.py"
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}

    def run(*args):
        return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True,
                              cwd=tmp_path, env=env, timeout=120)
    (tmp_path / "traces").mkdir()
    rows = ["sample,file,status,age"]
    for i, (scale, status) in enumerate([(1.0, "ND"), (1.2, "ND"), (0.9, ""), (0.4, "T2D"), (0.35, "T2D")]):
        _trace(tmp_path / "traces" / f"d{i}.csv", scale)
        rows.append(f"D{i},traces/d{i}.csv,{status},{40 + i}")
    rows.append("D9,traces/missing.csv,ND,50")                                    # a file that is not there
    (tmp_path / "sheet.csv").write_text("\n".join(rows) + "\n")
    done = run("sheet.csv", "--project", project.name, "--label-columns", "status", "--phases", PHASES, *OPTIONS)
    assert done.returncode == 0, done.stderr
    assert "5 of 6 samples recorded" in done.stdout and "- D9:" in done.stdout
    assert "status=ND n=2" in done.stdout and "status=T2D n=2" in done.stdout
    with Ledger(project) as ledger:
        (assay,) = ledger.assays()
        assert assay.startswith("perifusion insulin [baseline=5-20,first=20-35")
        labels = {r["sample"]: r["labels"] for r in ledger.rows(assay)}
    assert labels == {"D0": {"status": "ND"}, "D1": {"status": "ND"}, "D2": {}, "D3": {"status": "T2D"},
                      "D4": {"status": "T2D"}}                                    # only the label column, none if empty
    single = json.loads((tmp_path / "ledger_build" / "D4_perifusion_metrics.json").read_text())["metrics"]
    assert single["baseline"] == 0.35                                             # the same measurement as one by one
    assert "Lab reference, perifusion insulin [baseline=5-20" in (project / "MEMORY.md").read_text()
    assert "Error" in run("sheet.csv", "--project", project.name).stderr            # no standard measurement given
    assert "set per sample" in run("sheet.csv", "--project", project.name, "--phases", PHASES, "--record").stderr


def use_project(project):
    from core.session import new_session, use_session
    return use_session(new_session(project=project.name))
