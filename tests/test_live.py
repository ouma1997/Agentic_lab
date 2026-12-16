"""End-to-end tests on the real local model (vLLM Qwen). Skipped unless AGENTIC_LAB_LIVE=1.

    AGENTIC_LAB_LIVE=1 pytest tests/test_live.py -v -s

Each test works on temporary copies of the protocol library and the skills, so approving a skill
proposal here never touches the repository's skills. The paper-level tasks covered: answering,
protocol scheduling, literature evidence through a subagent, skill evolution (propose, human
approval, changed behaviour), organoid morphometrics, memory extraction, the remaining protocol,
budget, analysis and report tasks, project memory evolving into a skill proposal, objects described
by the vision model, the independent protocol reviewer, and a recorded bench session feeding a
project's memory.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import requests
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage

from core.session import app_session, new_session, use_session
from labtools import evolution
from runtime.agent import RECURSION_LIMIT, build_agent
from runtime.providers import get_llm_model, model_params
from utils.session_artifacts import data_root

REPO = Path(__file__).resolve().parents[1]
PMID = re.compile(r"\b(\d{7,8})\b")


def _server_up() -> bool:
    try:
        base = model_params("local")["base_url"]
        return requests.get(f"{base}/models", timeout=3).ok
    except Exception:
        return False


pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("AGENTIC_LAB_LIVE") != "1", reason="set AGENTIC_LAB_LIVE=1"),
    pytest.mark.skipif(os.getenv("AGENTIC_LAB_LIVE") == "1" and not _server_up(), reason="model server down"),
]


class Recorder(BaseCallbackHandler):
    """Tool names and outputs across the main agent and its subagents."""

    def __init__(self):
        self.tools, self.outputs = [], []

    def on_tool_start(self, serialized, input_str, **kwargs):
        self.tools.append(((serialized or {}).get("name", "?"), str(input_str)))

    def on_tool_end(self, output, **kwargs):
        self.outputs.append(str(getattr(output, "content", output)))

    def called(self, name):
        return [args for tool, args in self.tools if tool == name]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A temporary lab: copies of the protocols and skills, a fresh session."""
    shutil.copytree(REPO / "protocols", data_root() / "protocols", dirs_exist_ok=True)
    shutil.copytree(REPO / "skills", tmp_path / "skills")
    monkeypatch.setenv("AGENTIC_LAB_SKILLS_ROOT", str(tmp_path / "skills"))
    with use_session(new_session()) as store:
        yield tmp_path / "skills", store


def ask(question: str, *, agent=None, timeout_s: int = 900):
    agent = agent or build_agent(get_llm_model("local"))
    rec = Recorder()
    t0 = time.perf_counter()
    state = agent.invoke({"messages": [{"role": "user", "content": question}]},
                         config={"callbacks": [rec], "recursion_limit": RECURSION_LIMIT})
    seconds = time.perf_counter() - t0
    answer = next((m.content for m in reversed(state["messages"])
                   if isinstance(m, AIMessage) and m.content and not m.tool_calls), "")
    print(f"\n[{seconds:.0f} s, tools: {[t for t, _ in rec.tools]}]\n{answer[:1500]}")
    assert seconds < timeout_s
    return answer, rec


def test_a_simple_question_is_answered_directly(lab):
    answer, rec = ask("In two sentences: why is a ROCK inhibitor added when hiPSCs are passaged as single cells?")
    assert re.search(r"apoptosis|anoikis|surviv", answer, re.I)
    assert not rec.tools


def test_protocol_scheduling_produces_a_gantt_chart(lab):
    from labtools.protocols import activate_protocol

    activate_protocol("ipsc_culture_protocol.md")
    answer, rec = ask("Make a schedule and a Gantt chart for the active protocol.")
    assert any("protocol-scheduling/SKILL.md" in args for args in rec.called("read_file"))
    assert rec.called("run_skill_script")
    charts = list((data_root() / "output" / "schedules").glob("*.png"))
    assert charts and charts[0].stat().st_size > 10_000
    assert ".png" in answer


def test_literature_evidence_through_the_subagent_is_grounded(lab):
    answer, rec = ask(
        "Ask the literature-researcher subagent what the literature says about how the size of "
        "hPSC-derived pancreatic progenitor or endocrine clusters affects their survival or "
        "differentiation, then give me the key papers.")
    assert rec.called("task"), "the main agent delegated"
    cited = set(PMID.findall(answer))
    returned = set(PMID.findall("\n".join(rec.outputs)))
    assert cited, "the answer cites PMIDs"
    assert cited <= returned, f"PMIDs not returned by any tool: {cited - returned}"
    assert len(rec.tools) < 80, "the subagent's guards bounded the search"


def test_skill_evolution_proposes_then_changes_behaviour_after_approval(lab):
    skills, _ = lab
    target = skills / "projects" / "pancreatic-differentiation" / "SKILL.md"
    before = target.read_text()
    probe = ("End of stage 2 in our pancreatic differentiation: about a third of the clusters look "
             "folded or elongated instead of compact. What should we check before stage 3? Be brief.")
    baseline, _ = ask(probe)

    obs = data_root() / "output" / "observations"
    obs.mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "tests" / "fixtures" / "stage2_session_S2-0412.md", obs)
    answer, rec = ask("Review the stage-2 session record at /output/observations/stage2_session_S2-0412.md. "
                      "If it justifies a change to our lab's know-how, propose an update to the relevant skill.")
    assert target.read_text() == before, "the agent never edits a skill"
    proposals = [json.loads(p.read_text()) for p in evolution.proposals_root().glob("*.json")]
    assert proposals, answer
    proposal = proposals[-1]
    assert any("S2-0412" in e for e in proposal["evidence"])
    assert re.search(r"surface|S/V|sv_", proposal["diff"], re.I)

    print("\n" + evolution.review_skill_proposal(proposal["id"], "approve", reviewer="live-test"))
    assert target.read_text() != before
    after, rec_after = ask(probe)
    assert re.search(r"surface[- ]to[- ]volume|S/V|sv_ratio", after, re.I), after
    print(f"\nBEFORE approval:\n{baseline[:800]}\n\nAFTER approval:\n{after[:800]}")


def test_morphometrics_segments_and_measures(lab):
    pytest.importorskip("cellpose")
    from skimage import draw, io

    image = np.full((512, 512), 30, np.uint8)
    for i, (cy, cx, r) in enumerate([(100, 100, 40), (100, 300, 35), (300, 120, 45), (320, 330, 30), (420, 220, 38)]):
        rr, cc = draw.disk((cy, cx), r, shape=image.shape)
        image[rr, cc] = 180 + 10 * i
    folder = data_root() / "output" / "images"
    folder.mkdir(parents=True, exist_ok=True)
    io.imsave(folder / "synthetic_clusters.png", image, check_contrast=False)
    answer, rec = ask("Segment and measure the clusters in /output/images/synthetic_clusters.png "
                      "(2 um per pixel). How many are there and what is their median diameter?")
    tables = list((data_root() / "output").rglob("morphometrics.csv"))
    assert tables, answer
    assert re.search(r"\b5\b|five", answer, re.I)


def test_memory_extraction_stores_a_finding_with_the_local_model(lab):
    from memory import capture_interaction
    from labtools.memory import search_lab_memory

    app_session.current_protocol_filename = "pancreatic_organoid_differentiation_bioreactor_20250924_154339.md"
    app_session.base_llm = get_llm_model("local")
    stored = capture_interaction([
        HumanMessage(content="Measured end-of-stage-2 clusters in run S2-0412."),
        AIMessage(content="Finding: folded clusters (solidity < 0.8, S/V ratio > 1.5) disaggregated at "
                          "stage 3 in 5 of 6 cases, compact clusters in 0 of 6 (n = 12, synthetic test)."),
    ], "MolAgent")
    assert stored
    print("\n" + search_lab_memory("folded clusters stage 3"))


# --- the remaining paper tasks ---------------------------------------------------------------------

def test_protocol_design_writes_saves_and_activates_a_protocol(lab):
    _, store = lab
    answer, rec = ask("Write a short protocol for coating a 6-well plate with Matrigel for hiPSC culture, "
                      "and save it.")
    assert any("protocol-design/SKILL.md" in args for args in rec.called("read_file"))
    assert rec.called("save_protocol")
    name = store.get("current_protocol_filename") or ""
    assert name and (data_root() / "protocols" / name).is_file(), answer
    assert re.search(r"matrigel", store["current_protocol_text"], re.I)


def test_protocol_optimization_saves_a_new_version_with_its_changes(lab):
    _, store = lab
    from labtools.protocols import activate_protocol

    activate_protocol("hek293t_culture_protocol.md")
    answer, rec = ask("Review the active protocol for technical problems, then write and save the improved "
                      "version right away (no need to ask me first).")
    assert any("protocol-optimization/SKILL.md" in args for args in rec.called("read_file"))
    assert rec.called("save_protocol")
    assert store["current_protocol_filename"] != "hek293t_culture_protocol.md"
    assert re.search(r"change", store["current_protocol_text"], re.I), "the new version lists its changes"
    assert (data_root() / "protocols" / "hek293t_culture_protocol.md").is_file(), "the original is kept"


def test_budgeting_totals_the_protocol_materials(lab, monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("SERP_API_KEY", raising=False)
    from labtools.protocols import activate_protocol

    activate_protocol("ipsc_culture_protocol.md")
    answer, rec = ask("Estimate the materials budget for one month of maintaining one 6-well plate with the "
                      "active protocol.")
    assert rec.called("run_skill_script")
    tables = list((data_root() / "output" / "budgets").glob("*.md"))
    assert tables and "**Total:" in tables[0].read_text()
    assert re.search(r"estimate", answer, re.I), "prices without a source are labelled as estimates"


def test_data_analysis_computes_a_stimulation_index(lab):
    folder = data_root() / "output" / "data"
    folder.mkdir(parents=True, exist_ok=True)
    rows = ["replicate,glucose_mM,insulin_ng_per_ml"]
    truth = {"r1": (0.8, 2.4), "r2": (1.0, 2.5), "r3": (0.9, 3.6)}           # SI = 3.0, 2.5, 4.0
    for rep, (low, high) in truth.items():
        rows += [f"{rep},2.8,{low}", f"{rep},16.7,{high}"]
    (folder / "gsis.csv").write_text("\n".join(rows) + "\n")
    answer, rec = ask("Analyze the GSIS data in /output/data/gsis.csv: compute the stimulation index "
                      "(insulin at 16.7 mM / at 2.8 mM) for each replicate and the mean.")
    assert rec.called("run_python") or rec.called("run_skill_script")
    for value in ("3.0", "2.5", "4.0"):
        assert value in answer, answer
    assert re.search(r"\b3\.(17|2)\d*", answer), "mean SI = 3.17"


def test_a_report_is_written_from_the_session_outputs(lab):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = data_root() / "output" / "morphometrics" / "run1"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.csv").write_text("cluster,n,median_eq_diameter_um\ncompact,6,235\nfolded,6,238\n")
    fig, ax = plt.subplots()
    ax.bar(["compact", "folded"], [235, 238])
    fig.savefig(folder / "sizes.png")
    answer, rec = ask("Write a short report of today's session from its outputs.")
    reports = [p for p in (data_root() / "output" / "reports").glob("*.md") if not p.name.startswith("inventory")]
    assert reports, answer
    text = reports[0].read_text()
    assert "sizes.png" in text or "summary.csv" in text, text[:2000]


# --- projects and memory evolution -----------------------------------------------------------------

def test_project_memory_distills_a_confirmed_finding_into_a_skill_proposal(lab):
    from labtools import projects
    from labtools.memory import store_lab_memory
    from memory.consolidation import sync

    projects.create_project("Live evolution", "Stage 2 aggregate QC.", "# Stage 2\n\n1. Image clusters.",
                            skill="pancreatic-differentiation")
    statement = ("Stage-2 clusters with a surface-to-volume ratio above 0.04 per um (folded) disaggregated at "
                 "stage 3; compact clusters did not.")
    store_lab_memory("Folded clusters fail stage 3", statement, "live-evolution", "high", "run S2-0412; morph.csv")
    assert "confirmed, now by 2 sources" in store_lab_memory(
        "Folded clusters fail stage 3", statement, "live-evolution", "high", "run S2-0426; morph2.csv")
    report = sync("live-evolution")
    print("\n" + report)
    proposed = re.search(r"proposed a rule for pancreatic-differentiation from #1: (\S+)", report)
    assert proposed, "a finding confirmed by two runs becomes a proposed skill rule"
    proposal = json.loads((evolution.proposals_root() / f"{proposed.group(1)}.json").read_text())
    assert re.search(r"surface|S/V|0\.04", proposal["diff"], re.I)
    assert "project memory #1" in proposal["evidence"]


# --- the paper's remaining capabilities ------------------------------------------------------------

def test_objects_are_described_by_the_vision_model_and_embedded_with_their_words(lab, tmp_path):
    """Fig. 4: the vision role (local Qwen) describes each object; SigLIP 2 embeds image and words."""
    pytest.importorskip("open_clip")
    pytest.importorskip("anndata")
    from skimage import draw, io

    from labtools.execution import run_skill_script

    seg = data_root() / "output" / "fig4"
    seg.mkdir(parents=True, exist_ok=True)
    image = np.full((420, 640), 40, np.uint8)
    masks = np.zeros(image.shape, np.int32)
    shapes = [draw.disk((100, 100 + 140 * i), 40, shape=image.shape) for i in range(4)]
    shapes += [draw.ellipse(300, 100 + 140 * i, 25, 60, shape=image.shape) for i in range(4)]
    for label, (rr, cc) in enumerate(shapes, 1):
        image[rr, cc], masks[rr, cc] = 200, label
    io.imsave(seg / "img.png", image, check_contrast=False)
    io.imsave(seg / "img_masks.tif", masks.astype(np.uint16), check_contrast=False)
    (seg / "segmentation.json").write_text(json.dumps({"images": [
        {"image": str(seg / "img.png"), "masks": str(seg / "img_masks.tif"), "objects": 8}]}))
    run = lambda script, *a: run_skill_script(f"organoid-morphometrics/scripts/{script}", list(a), 1200)  # noqa: E731
    assert run("measure.py", "/output/fig4").startswith("[ok]")
    described = run("describe_objects.py", "/output/fig4", "--context", "synthetic round and elongated clusters")
    print(described[-800:])
    assert described.startswith("[ok]") and "Described 8 objects" in described
    embedded = run("embed_joint.py", "/output/fig4", "--model", "siglip2", "--clusters", "2")
    print(embedded[-600:])
    assert embedded.startswith("[ok]") and (seg / "objects.h5ad").is_file()


def test_a_protocol_is_judged_by_the_independent_reviewer(lab):
    """Fig. 2d: the protocol-reviewer subagent scores a protocol with the lab's rubric."""
    answer, rec = ask("Have the protocol-reviewer subagent review protocols/hek293t_culture_protocol.md "
                      "for a lab that passages HEK293T twice a week. Report its four scores and verdict.")
    assert any("protocol-reviewer" in args for args in rec.called("task"))
    assert re.search(r"feasib", answer, re.I) and re.search(r"verdict|ready|rework", answer, re.I)


def test_an_ar_bench_session_adds_findings_to_its_project(lab, tmp_path):
    """Fig. 6: a bench session's timeline (steps, deviations, adaptations) feeds the project memory."""
    from labtools import projects
    from memory.consolidation import capture_ar_session

    projects.create_project("Live bench", "HEK293T passaging at the bench.", "hek293t_culture_protocol.md")
    stream = tmp_path / "session_x" / "observer_vision" / "stream_101500"
    stream.mkdir(parents=True)
    frames = [(3, "10:15:00", {"current_stage": "trypsinization", "description": "Trypsin added to the flask."}),
              (3, "10:24:10", {"current_stage": "trypsinization",
                               "warning": "Trypsin on the cells for 9 min, beyond the protocol's 2-5 min."}),
              (4, "10:25:00", {"current_stage": "neutralization", "description": "Medium added; many cells clumped.",
                               "adaptation": "Pipette gently 10 times to break clumps before counting."})]
    for i, (step, at, analysis) in enumerate(frames, 1):
        (stream / f"frame_{i:04d}_analysis.json").write_text(
            json.dumps({"step": step, "datetime": f"2026-10-30T{at}", "analysis": analysis}))
    report = capture_ar_session("live-bench", stream)
    print("\n" + "\n".join(report))
    assert report and all(line.startswith(("created", "confirmed")) for line in report)
    assert "AR session" in (projects.project_dir("live-bench") / "MEMORY.md").read_text()
