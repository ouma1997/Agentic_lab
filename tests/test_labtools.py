"""labtools: the agent's plain-function tools (literature, protocols, memory, evolution, execution)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import labtools
from core.session import new_session, use_session
from labtools import evolution, execution, literature, projects, protocols, sources, web
from labtools.memory import get_lab_memory, search_lab_memory, store_lab_memory
from utils.session_artifacts import data_root, protocols_root


# --- literature -----------------------------------------------------------------------------------

class _Response:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code, self._payload, self.text = status, payload, text

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


@pytest.fixture
def fake_http(monkeypatch):
    calls = []
    monkeypatch.setattr(literature, "_last_call", [0.0])
    monkeypatch.setattr(literature.time, "sleep", lambda s: None)

    def install(responder):
        def get(url, params=None, timeout=None):
            calls.append((url, params))
            return responder(url, params)
        monkeypatch.setattr(literature.requests, "get", get)
        return calls
    return install


def test_pubmed_lists_pmid_year_journal_title(fake_http):
    def respond(url, params):
        if "esearch" in url:
            return _Response(payload={"esearchresult": {"idlist": ["111", "222"]}})
        return _Response(payload={"result": {"111": {"pubdate": "2021 Mar", "source": "Cell Stem Cell",
                                                     "title": "Cluster size"},
                                             "222": {"pubdate": "2019", "source": "Nature", "title": "B"}}})
    fake_http(respond)
    out = sources.search_sources("aggregate size", "pubmed", 2)
    assert out.splitlines() == ["## pubmed", "PMID 111 | 2021 | Cell Stem Cell | Cluster size",
                                "PMID 222 | 2019 | Nature | B"]


def test_literature_sources_record_what_they_returned_and_read(fake_http):
    def respond(url, params):
        if "esearch" in url:
            return _Response(payload={"esearchresult": {"idlist": ["555"]}})
        if "esummary" in url:
            return _Response(payload={"result": {"555": {"title": "T"}}})
        return _Response(text="abstract")
    fake_http(respond)
    with use_session(new_session()):
        sources.search_sources("x", "pubmed")
        assert literature.cited_sources() == ({"555"}, set())
        literature.fetch_pubmed_abstracts("555")
        assert literature.cited_sources() == ({"555"}, {"555"})


def test_ncbi_requests_retry_when_throttled(fake_http):
    state = {"n": 0}

    def respond(url, params):
        state["n"] += 1
        if state["n"] == 1:
            return _Response(status=429)
        if "esearch" in url:
            return _Response(payload={"esearchresult": {"idlist": []}})
    fake_http(respond)
    assert sources.search_sources("x", "pubmed").startswith("## pubmed\nNo results for: x. Fewer")
    assert state["n"] == 2


def test_source_errors_are_returned_not_raised(fake_http):
    def respond(url, params):
        raise ConnectionError("offline")
    fake_http(respond)
    assert "Error: search failed (ConnectionError: offline)" in sources.search_sources("x", "pubmed")
    assert literature.fetch_pubmed_abstracts("abc").startswith("Error: give comma-separated")


def test_europepmc_marks_preprints(fake_http):
    fake_http(lambda url, params: _Response(payload={"resultList": {"result": [
        {"doi": "10.1101/x", "pubYear": "2026", "source": "PPR", "title": "Preprint"},
        {"pmid": "333", "pubYear": "2024", "source": "MED", "journalTitle": "Dev Cell", "title": "Paper"}]}}))
    out = sources.search_sources("organoid AND SRC:PPR", "europepmc")
    assert "DOI 10.1101/x | 2026 | preprint | Preprint" in out and "PMID 333" in out


@pytest.fixture
def fake_api(monkeypatch):
    """Answer the JSON APIs that sources call through requests.request."""
    calls = []

    def install(payload):
        def request(method, url, **kwargs):
            calls.append((method, url, kwargs))
            return _Response(payload=payload)
        monkeypatch.setattr(sources.requests, "request", request)
        return calls
    return install


def test_several_sources_in_one_call_and_unknown_or_unconfigured_ones(fake_http, fake_api, monkeypatch):
    for key in ("SERP_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    fake_http(lambda url, params: _Response(payload={"esearchresult": {"idlist": []}}))
    out = sources.search_sources("x", "pubmed, nosuch, web")
    assert "## pubmed\nNo results for: x" in out
    assert "## nosuch\nError: unknown source" in out
    assert "## web\nError: not configured; it needs SERP_API_KEY or TAVILY_API_KEY" in out


def test_the_web_source_uses_serpapi_when_its_key_is_set(fake_api, monkeypatch):
    monkeypatch.setenv("SERP_API_KEY", "k")
    calls = fake_api({"organic_results": [{"title": "Matrigel 354277", "link": "https://v.example/m",
                                           "snippet": "USD 480"}]})
    out = sources.search_sources("Corning 354277 price", "web", 3)
    assert out == "## web\nMatrigel 354277\n  https://v.example/m\n  USD 480"
    assert calls[0][1] == "https://serpapi.com/search" and calls[0][2]["params"]["num"] == 3


def test_protocols_io_falls_back_to_word_pairs(monkeypatch):
    monkeypatch.setenv("PROTOCOLS_IO_TOKEN", "t")
    keys = []

    def request(method, url, **kwargs):
        key = kwargs["params"]["key"]
        keys.append(key)
        items = [{"title": "Midbrain DA neurons", "uri": "da-1", "doi": "dx.doi.org/10.17504/x"}] \
            if key == "dopaminergic neuron" else []
        return _Response(payload={"items": items})
    monkeypatch.setattr(sources.requests, "request", request)
    out = sources.search_sources("iPSC dopaminergic neuron differentiation", "protocols_io", 5)
    assert out == ("## protocols_io\nMidbrain DA neurons | DOI dx.doi.org/10.17504/x\n"
                   "  https://www.protocols.io/view/da-1")
    assert keys == ["iPSC dopaminergic neuron differentiation", "iPSC dopaminergic", "dopaminergic neuron",
                    "neuron differentiation"]
    keys.clear()
    assert sources.search_sources("ReLeSR passaging", "protocols_io", 5).startswith("## protocols_io\nNo results")
    assert keys == ["ReLeSR passaging", "passaging ReLeSR", "ReLeSR", "passaging"]


def test_cellosaurus_lines_name_the_accession_and_species(fake_api):
    fake_api({"Cellosaurus": {"cell-line-list": [{
        "accession-list": [{"type": "primary", "value": "CVCL_0063"}],
        "name-list": [{"type": "identifier", "value": "HEK293T"}],
        "category": "Transformed cell line", "species-list": [{"label": "Homo sapiens (Human)"}]}]}})
    out = sources.search_sources("HEK293T", "cellosaurus")
    assert "CVCL_0063 | HEK293T | Transformed cell line | Homo sapiens (Human)" in out


def test_the_tool_description_lists_every_source():
    for name, source in sources.SOURCES.items():
        assert f"- {name}: {source.about}" in sources.search_sources.__doc__


def test_fpbase_lines_give_spectra_and_brightness(fake_api):
    fake_api([{"name": "mNeonGreen", "slug": "mneongreen", "agg": "m", "doi": "10.1038/nmeth.2413",
               "states": [{"ex_max": 506, "em_max": 517, "brightness": 92.8, "qy": 0.8, "pka": 5.7, "maturation": 10.0}]}])
    out = sources.search_sources("mNeonGreen", "fpbase")
    assert "mNeonGreen | ex 506 nm, em 517 nm | brightness 92.8" in out and "fpbase.org/protein/mneongreen" in out


def test_read_document_reads_local_pdfs_and_text(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt

    fig = plt.figure()
    fig.text(0.1, 0.5, "Stage 2 clusters measured 235 um")
    fig.savefig(tmp_path / "notes.pdf")
    (tmp_path / "notes.md").write_text("# Run S2-0412\n\nFolded clusters: 5 of 6.")
    assert "Stage 2 clusters measured 235 um" in web.read_document(str(tmp_path / "notes.pdf"))
    assert web.read_document(str(tmp_path / "notes.md")).startswith("# Run S2-0412")
    assert web.read_document(str(tmp_path / "missing.pdf")).startswith("Error: no file")


def test_long_documents_come_in_parts_or_as_the_passages_a_query_asks_for(tmp_path):
    paragraphs = [f"Paragraph {i}: " + ("filler words " * 40) for i in range(40)]
    paragraphs[25] = "Paragraph 25: the T cell to organoid ratio was 5:1 and killing was read at 48 h. " + "x " * 100
    (tmp_path / "paper.md").write_text("\n".join(paragraphs))
    first = web.read_document(str(tmp_path / "paper.md"))
    assert first.startswith("Part 1 of ") and "[part 1 of" in first and len(first) < 8192    # below the pruner
    last = int(first.split("Part 1 of ")[1].split()[0])
    assert web.read_document(str(tmp_path / "paper.md"), part=last).endswith("the last]")
    found = web.read_document(str(tmp_path / "paper.md"), query="T cell organoid ratio killing")
    assert "Paragraph 25: the T cell to organoid ratio was 5:1" in found and len(found) < 8192
    web.read_document(str(tmp_path / "paper.md"), query="seeding density")
    third = web.read_document(str(tmp_path / "paper.md"), query="cells per well")      # hunting: stop it
    assert third.startswith("Note:") and "not reported by this paper" in third


def test_a_query_finds_passages_in_text_broken_at_every_line(tmp_path):
    """A PDF's text has a line break per printed line and no blank lines; lines are short."""
    text = ("Methods. Astrocytes were thawed and expanded for one week before use in the experiments.\n" * 40
            + "Astrocytes were seeded at 40,000 cells per well of a 24-well plate on PDL and laminin.\n"
            + "Neurons followed three days later at a density of 100,000 cells per well.\n"
            + "Results. Synapse density rose until day 21 in every condition that was tested here.\n" * 40)
    (tmp_path / "paper.txt").write_text(text)
    found = web.read_document(str(tmp_path / "paper.txt"), query="astrocyte seeding density per well")
    assert found.startswith("Passages of") and "seeded at 40,000 cells per well" in found


def test_a_query_returns_a_protocols_short_steps_and_a_short_document_whole(tmp_path):
    steps = [f"{i}. Feed the cells with 2 mL of medium on day {i}." for i in range(1, 200)]
    steps[150] = "151. Plate HEK cells in a 24-well plate: 100K per well."
    (tmp_path / "protocol.md").write_text("\n\n".join(["# Long protocol", *steps]))
    found = web.read_document(str(tmp_path / "protocol.md"), query="HEK plate per well")
    assert found.startswith("Passages of") and "151. Plate HEK cells in a 24-well plate: 100K per well." in found
    (tmp_path / "short.md").write_text("# HEK transfection\n\n1. Plate HEK cells: 100K per well.\n\n2. Transfect.")
    whole = web.read_document(str(tmp_path / "short.md"), query="Lipofectamine ratio")   # no passage matches
    assert whole.startswith("# HEK transfection") and "2. Transfect." in whole


def test_read_document_reads_open_access_full_text_and_records_it_as_read(fake_http):
    def respond(url, params):
        if "fullTextXML" in url:
            return _Response(text="<article><front><abstract><p>Summary here.</p></abstract></front>"
                                  "<body><sec><title>Results</title><p>Clusters &amp; size.</p></sec></body>"
                                  "<back><ref-list>refs</ref-list></back></article>")
        return _Response(payload={"resultList": {"result": [{"pmid": "111111", "pmcid": "PMC9", "isOpenAccess": "Y"}]}})
    fake_http(respond)
    with use_session(new_session()):
        text = web.read_document("PMID 111111")
        assert "Summary here." in text and "Results\nClusters & size." in text and "refs" not in text
        assert literature.cited_sources() == ({"111111"}, {"111111"})  # the citation guard accepts it


def test_read_document_reads_a_protocols_io_protocol_through_the_api(monkeypatch):
    monkeypatch.setenv("PROTOCOLS_IO_TOKEN", "t")
    asked = []

    def get(url, params=None, timeout=None, headers=None):
        asked.append(url)
        return _Response(payload={"payload": {
            "title": "Splitting hPSCs ", "doi": "dx.doi.org/10.17504/protocols.io.4rtgv6n",
            "url": "https://www.protocols.io/view/split-4rtgv6n", "description": "Non-enzymatic splitting.",
            "materials_text": "ReLeSR (STEMCELL, 05872)", "steps": [
                {"section": "Preparation", "step": "Warm E8."}, {"section": "Preparation", "step": "Add ROCK inhibitor."},
                {"section": "<p>Splitting</p>", "step": "Add ReLeSR for 30 s, aspirate, wait 5 min."}]}})
    monkeypatch.setattr(web.requests, "get", get)
    text = web.read_document("https://www.protocols.io/view/split-4rtgv6n")
    assert asked == ["https://www.protocols.io/api/v4/protocols/split-4rtgv6n"]
    assert text.startswith("# Splitting hPSCs\nDOI dx.doi.org/10.17504/protocols.io.4rtgv6n")
    assert "## Materials\nReLeSR (STEMCELL, 05872)" in text
    assert "## Preparation\n1. Warm E8.\n2. Add ROCK inhibitor.\n## Splitting\n3. Add ReLeSR" in text
    web.read_document("DOI dx.doi.org/10.17504/protocols.io.4rtgv6n")
    assert asked[-1].endswith("/protocols/10.17504/protocols.io.4rtgv6n")


def test_read_document_falls_back_to_the_abstract_without_open_access(fake_http):
    def respond(url, params):
        if "efetch" in url:
            return _Response(text="An abstract.")
        return _Response(payload={"resultList": {"result": [{"pmid": "222222", "isOpenAccess": "N"}]}})
    fake_http(respond)
    with use_session(new_session()):
        assert web.read_document("222222").endswith("An abstract.")


def test_generate_figure_saves_the_image_models_drawing(monkeypatch):
    import base64
    import sys
    import types

    from labtools import figures

    calls = []

    class FakeImages:
        def generate(self, **kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(data=[types.SimpleNamespace(b64_json=base64.b64encode(b"PNG").decode())])

    class FakeOpenAI:
        def __init__(self, api_key=None, base_url=None):
            self.images = FakeImages()

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeOpenAI))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    out = figures.generate_figure("Workflow: desk, bench, memory.", "workflow")
    assert "AI-generated schematic by openai:gpt-image-1" in out
    assert (data_root() / "output" / "figures" / "workflow.png").read_bytes() == b"PNG"
    assert calls[0]["model"] == "gpt-image-1" and calls[0]["prompt"] == "Workflow: desk, bench, memory."
    monkeypatch.delenv("OPENAI_API_KEY")
    assert "needs its API key" in figures.generate_figure("x")


# --- protocols -------------------------------------------------------------------------------------

class _LiveXR:
    pass


def test_save_activates_and_lists_a_protocol():
    with use_session(new_session()) as store:
        out = protocols.save_protocol("# iPSC passaging\n\n1. Warm medium.")
        assert "Active protocol" in out
        assert store["current_protocol_text"].startswith("# iPSC passaging")
        name = store["current_protocol_filename"]
        assert (protocols_root() / name).is_file() and name.startswith("ipsc_passaging_")
        assert f"* {name}: iPSC passaging" in protocols.list_protocols()
        assert protocols.read_protocol().startswith(f"Active protocol: {name}")
        assert protocols.read_protocol(name).startswith("# iPSC passaging")


def test_a_live_ar_session_stages_instead_of_swapping():
    with use_session(new_session(observer_ws_agent=_LiveXR(), current_protocol_text="# followed",
                                 current_protocol_filename="followed.md")) as store:
        out = protocols.save_protocol("# a new protocol")
        assert "Not activated" in out and "followed.md" in out
        assert store["current_protocol_text"] == "# followed"
        assert store["staged_protocol_text"] == "# a new protocol"


def test_reactivating_the_same_protocol_during_ar_is_not_a_swap():
    root = protocols_root()
    root.mkdir(parents=True, exist_ok=True)
    (root / "same.md").write_text("# same\n")
    with use_session(new_session(observer_ws_agent=_LiveXR(), current_protocol_text="# same")) as store:
        assert protocols.activate_protocol("same.md") == "Active protocol: same.md."
        assert not store.get("staged_protocol_text")


def test_protocol_names_cannot_escape_the_library():
    with use_session(new_session()):
        assert protocols.read_protocol("../../etc/passwd").startswith("Error: no protocol named")
        assert protocols.save_protocol("   ").startswith("Error")
        assert protocols.read_protocol().startswith("Error: no active protocol")


# --- projects --------------------------------------------------------------------------------------

def _project(name="Pancreas QC run"):
    (protocols_root()).mkdir(parents=True, exist_ok=True)
    (protocols_root() / "qc_base.md").write_text("# Stage QC\n\n1. Count clusters.")
    out = projects.create_project(name, "Check stage 2 clusters.", "qc_base.md")
    assert "Its protocol is version 1" in out, out
    return projects.project_dir("pancreas-qc-run" if name == "Pancreas QC run" else name.lower().replace(" ", "-"))


def test_a_project_starts_from_a_library_protocol_and_lists_it():
    path = _project()
    assert (path / "LAB_PROTOCOL.md").read_text().startswith("# Stage QC")
    assert "pancreas-qc-run: Pancreas QC run | protocol v1: Stage QC" in projects.list_projects()
    shown = projects.read_project("pancreas-qc-run")
    assert "v1 (" in shown and "protocols/qc_base.md" in shown and "1. Count clusters." in shown
    assert projects.create_project("Pancreas QC run").startswith("Error: project pancreas-qc-run already exists")
    assert projects.create_project("X", protocol="nope.md").startswith("Error: no protocol named nope.md")
    assert projects.create_project("Y", skill="no-such-skill").startswith("Error: no project skill")


def test_protocol_versions_are_kept_and_hand_edits_become_versions():
    path = _project("Versioned run")
    out = projects.update_project_protocol("versioned-run", "# Stage QC\n\n1. Count clusters.\n2. Measure S/V.", "add S/V")
    assert "protocol version 2 saved" in out
    (path / "LAB_PROTOCOL.md").write_text("# Stage QC\n\n1. Count clusters by hand.")      # edited outside the tools
    projects.update_project_protocol("versioned-run", "# Stage QC\n\n3. New step.", "third")
    history = projects._meta(path)["history"]
    assert [h["note"] for h in history] == ["first version", "add S/V", "edited by hand", "third"]
    assert (path / "protocol_versions" / "v3.md").read_text().endswith("by hand.")
    assert projects.update_project_protocol("versioned-run", "# Stage QC\n\n3. New step.", "same").startswith("Error")
    assert projects.update_project_protocol("nope", "x", "y").startswith("Error: no project nope")


def test_the_persona_carries_the_project_its_protocol_version_and_what_it_learned():
    path = _project("Persona run")
    (path / "MEMORY.md").write_text("- Folded clusters fail stage 3 (S2-0412).")
    text = projects.persona("persona-run")
    assert text.startswith("# Project: Persona run") and "project id: persona-run" in text
    assert "## Lab protocol (version 1)" in text and "1. Count clusters." in text
    assert "## What this project has learned\n\n- Folded clusters fail" in text
    assert projects.persona("nope") == ""


def test_load_into_session_sets_the_keys_the_ar_gateway_reads():
    _project("Bench run")
    with use_session(new_session()) as store:
        assert projects.load_into_session("bench-run") is None
        assert store["project"] == "bench-run"
        assert store["current_protocol_text"].startswith("# Stage QC")
        assert store["current_protocol_filename"] == "projects/bench-run/LAB_PROTOCOL.md"
        store["observer_ws_agent"] = _LiveXR()                          # AR guidance is live
        projects.update_project_protocol("bench-run", "# Stage QC v2\n", "revised")
        assert store["current_protocol_text"].startswith("# Stage QC\n")  # not swapped under the wearer
        assert store["staged_protocol_text"] == "# Stage QC v2\n"
    assert projects.load_into_session("nope", new_session()).startswith("Error")


# --- memory ----------------------------------------------------------------------------------------

def test_outside_projects_memory_is_the_active_protocols(tmp_path):
    with use_session(new_session(current_protocol_filename="pancreatic.md")):
        assert store_lab_memory("Folded clusters fall apart",
                                "Stage-2 clusters with S/V > 0.04 per um disaggregated (S2-0412).",
                                confidence="high") == "Stored."
        found = search_lab_memory("folded clusters")
        assert "Folded clusters fall apart" in found and "(high;" in found


def test_in_a_project_a_repeat_confirms_and_only_a_new_source_adds_support():
    projects.create_project("Memory run", protocol="# P\n\n1. Step.")
    with use_session(new_session(project="memory-run")):
        out = store_lab_memory("Folded clusters fail", "Folded stage-2 clusters fail stage 3 (5 of 6).",
                               confidence="high", evidence="run S2-0412; /output/morph.csv")
        assert out == "Stored as finding #1."
        assert "already known from this source" in store_lab_memory(
            "Folded clusters fail", "Folded stage-2 clusters fail stage 3 (5 of 6).", evidence="run S2-0412")
        assert "confirmed, now by 2 sources" in store_lab_memory(
            "Folded clusters fail", "Folded stage-2 clusters fail stage 3.", evidence="run S2-0426")
        found = search_lab_memory("folded clusters")
        assert "#1 Folded clusters fail" in found and "confirmed 2x" in found and "run S2-0426" in found
        reworded = store_lab_memory("Folded clusters do not pass stage 3",
                                    "In run S2-0501 the folded clusters again did not pass stage 3.", evidence="run S2-0501")
        assert reworded.startswith("Stored as finding #2, apart from the similar #1 (Folded clusters fail)")
    assert "Folded stage-2 clusters fail stage 3" in projects.persona("memory-run")   # the digest reaches the prompt


def test_an_unknown_memory_backend_is_reported(monkeypatch):
    monkeypatch.setenv("AGENTIC_LAB_MEMORY_BACKEND", "nope")
    assert search_lab_memory("x").startswith("Error: memory unavailable")


# --- evolution -------------------------------------------------------------------------------------

@pytest.fixture
def skills(tmp_path, monkeypatch):
    root = tmp_path / "skills"
    (root / "projects" / "pancreas-qc").mkdir(parents=True)
    (root / "projects" / "pancreas-qc" / "SKILL.md").write_text(
        "---\nname: pancreas-qc\ndescription: QC.\n---\n\n## Stage 2\n\n- Clusters 150-300 um.\n")
    monkeypatch.setenv("AGENTIC_LAB_SKILLS_ROOT", str(root))
    return root


def _proposal_id(message):
    return message.split()[1]


def test_a_proposal_never_edits_the_skill(skills):
    before = (skills / "projects/pancreas-qc/SKILL.md").read_text()
    out = evolution.propose_skill_update("pancreas-qc", "Folded clusters fail.", ["S2-0412"],
                                         "- Clusters 150-300 um.\n",
                                         "- Clusters 150-300 um.\n- Flag S/V > 0.04 per um.\n")
    assert "pending review" in out
    assert (skills / "projects/pancreas-qc/SKILL.md").read_text() == before
    listing = evolution.list_skill_proposals()
    assert "+- Flag S/V > 0.04 per um." in listing and "S2-0412" in listing


def test_approval_updates_the_skill_and_logs_the_decision(skills):
    pid = _proposal_id(evolution.propose_skill_update("pancreas-qc", "r", ["S2-0412"], "", "- New rule."))
    assert evolution.review_skill_proposal(pid, "approve", note="ok", reviewer="researcher").endswith(
        "Updated skills/projects/pancreas-qc/SKILL.md.")
    assert "- New rule." in (skills / "projects/pancreas-qc/SKILL.md").read_text()
    log = (skills / "EVOLUTION_LOG.md").read_text()
    assert "pancreas-qc | approved by researcher" in log and "S2-0412" in log
    assert evolution.review_skill_proposal(pid, "approve").startswith("Error: proposal")
    assert evolution.list_skill_proposals("approved").count("[approved]") == 1


def test_rejection_and_stale_proposals_leave_the_skill_alone(skills):
    skill = skills / "projects/pancreas-qc/SKILL.md"
    first = _proposal_id(evolution.propose_skill_update("pancreas-qc", "r", ["e"], "", "- A."))
    second = _proposal_id(evolution.propose_skill_update("pancreas-qc", "r", ["e"], "", "- B."))
    assert evolution.review_skill_proposal(first, "reject").endswith("rejected.")
    evolution.review_skill_proposal(_proposal_id(evolution.propose_skill_update(
        "pancreas-qc", "r", ["e"], "", "- C.")), "approve")
    assert evolution.review_skill_proposal(second, "approve").startswith("Error: the skill changed")
    assert "- A." not in skill.read_text() and "- B." not in skill.read_text()


def test_bad_proposals_are_refused(skills):
    assert evolution.propose_skill_update("nope", "r", ["e"], "", "x").startswith("Error: no unique skill")
    assert evolution.propose_skill_update("pancreas-qc", "r", [], "", "x").startswith("Error: a proposal needs evidence")
    assert evolution.propose_skill_update("pancreas-qc", "r", ["e"], "absent", "x").startswith("Error: old_text")


def test_the_review_cli(skills, capsys):
    pid = _proposal_id(evolution.propose_skill_update("pancreas-qc", "r", ["e"], "", "- CLI rule."))
    evolution.main(["list"])
    assert pid in capsys.readouterr().out
    evolution.main(["review", pid, "approve", "--note", "fine"])
    assert "approved" in capsys.readouterr().out


# --- execution -------------------------------------------------------------------------------------

def test_run_python_runs_out_of_process_and_reports_new_files():
    out = execution.run_python("import os\nprint(os.getpid())\nopen('result.csv','w').write('a,b\\n')")
    assert out.startswith("[ok]") and "result.csv" in out
    assert str(__import__("os").getpid()) not in out.splitlines()[1]


def test_run_python_saves_figures_that_were_drawn_but_not_saved():
    drawn = execution.run_python("import matplotlib.pyplot as plt\nplt.plot([1, 2], [3, 4])")
    assert "Saved figure_1.png" in drawn and "figure_1.png" in drawn.split("New files:")[1]
    kept = execution.run_python("import matplotlib.pyplot as plt\nplt.plot([1])\nplt.savefig('mine.png')")
    assert "mine.png" in kept and "Saved figure_" not in kept
    assert "line 1" in execution.run_python("raise ValueError('x')")     # tracebacks keep the code's lines


def test_run_python_reports_errors_and_timeouts():
    assert "error (exit code 1)" in execution.run_python("raise SystemExit(1)")
    assert execution.run_python("import time\ntime.sleep(5)", timeout=1) == "Error: timed out after 1 s."


def test_run_skill_script_only_runs_skill_scripts(skills):
    scripts = skills / "projects" / "pancreas-qc" / "scripts"
    scripts.mkdir()
    (scripts / "hello.py").write_text("import sys\nprint('hi', *sys.argv[1:])\n")
    assert "hi there" in execution.run_skill_script("pancreas-qc/scripts/hello.py", ["there"])
    assert "hi" in execution.run_skill_script("/skills/projects/pancreas-qc/scripts/hello.py")
    assert execution.run_skill_script("../../etc/passwd").startswith("Error: no skill script")
    (skills / "projects" / "pancreas-qc" / "notes.py").write_text("print(1)")
    assert execution.run_skill_script("pancreas-qc/notes.py").startswith("Error")


def test_run_skill_script_can_run_in_the_desk_sessions_folder(skills, tmp_path):
    """At the desk the agent works in a project folder; the tool's process is elsewhere."""
    scripts = skills / "topics" / "qc" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "where.py").write_text("import os, sys\nprint(os.getcwd(), *sys.argv[1:])\n")
    out = execution.run_skill_script("qc/scripts/where.py", ["/output/run", "/protocols/a.md"], folder=str(tmp_path))
    assert f"{tmp_path} {tmp_path / 'output' / 'run'} {data_root() / 'protocols' / 'a.md'}" in out
    assert execution.run_skill_script("qc/scripts/where.py", folder="projects/x").startswith("Error: folder")


# --- the package -----------------------------------------------------------------------------------

def test_tool_groups_are_disjoint_and_documented():
    groups = [labtools.CORE_TOOLS, labtools.SKILL_TOOLS, labtools.HUMAN_TOOLS]
    names = [f.__name__ for group in groups for f in group]
    assert len(names) == len(set(names))
    for function in (f for group in groups for f in group):
        assert function.__doc__ and len(function.__doc__.strip()) > 40, function.__name__
    assert labtools.review_skill_proposal not in labtools.CORE_TOOLS + labtools.SKILL_TOOLS


def test_labtools_imports_no_agent_framework():
    code = ("import sys, labtools; print([m for m in sys.modules "
            "if m.split('.')[0] in ('langchain', 'langgraph', 'deepagents', 'langchain_core')])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1] / "src")
    assert out.stdout.strip() == "[]", out.stdout + out.stderr
