"""MolAgent's runtime with a scripted model: skills, tools, guards, files, delegation, memory."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.messages import ToolMessage

import labtools
from core.session import new_session, use_session
from molagent import create_molagent_skill_agent
from runtime import guards
from runtime.subagents import load_subagent_specs
from tests.fakes import ScriptedChatModel, answer, call
from utils.session_artifacts import data_root


def _run(replies, text="go", store=None, **build):
    model = ScriptedChatModel(replies=list(replies))
    agent = create_molagent_skill_agent(model, **build)
    with use_session(store if store is not None else new_session()):
        state = agent.invoke({"messages": [{"role": "user", "content": text}]})
    return state, model


def _tool_results(state):
    return {m.name: str(m.content) for m in state["messages"] if isinstance(m, ToolMessage)}


def _system_text(model, i=0):
    content = model.prompts[i][0].content
    return content if isinstance(content, str) else "\n".join(b.get("text", "") for b in content if isinstance(b, dict))


def test_a_simple_question_needs_no_tools():
    state, model = _run([answer("ROCK inhibition prevents dissociation-induced apoptosis.")])
    assert state["messages"][-1].content.startswith("ROCK")
    assert len(model.prompts) == 1


def test_the_system_prompt_lists_skills_and_the_lab_context():
    store = new_session(current_protocol_text="# iPSC\n1. Feed daily.", current_protocol_filename="ipsc.md",
                        observer_live_context="## Live bench state\n- Current protocol step: 2",
                        uploaded_file_details={"gsis.csv": {"path": str(data_root() / "output" / "up" / "gsis.csv")}})
    _, model = _run([answer("ok")], store=store)
    system = _system_text(model)
    assert "You are MolAgent" in system
    assert "protocol-scheduling" in system and "pancreatic-differentiation" in system   # skill catalog
    assert "Active protocol: ipsc.md" in system and "Current protocol step: 2" in system
    assert "- gsis.csv: /output/up/gsis.csv" in system
    assert sum(type(m).__name__ == "SystemMessage" for m in model.prompts[0]) == 1      # Qwen: one, first


def test_a_project_session_works_under_the_project_persona():
    from labtools import projects

    projects.create_project("Runtime persona", "Aim.", "# Feeding\n\n1. Feed daily at 37 C.")
    store = new_session()
    assert projects.load_into_session("runtime-persona", store) is None
    _, model = _run([answer("ok")], store=store)
    system = _system_text(model)
    assert "# Project: Runtime persona" in system and "## Lab protocol (version 1)" in system
    assert "1. Feed daily at 37 C." in system and "Active protocol:" not in system


def test_skill_tools_appear_only_after_the_skill_is_read():
    state, _ = _run([call("list_skill_proposals", {}, "c1"),
                     call("read_file", {"file_path": "/skills/topics/skill-evolution/SKILL.md"}, "c2"),
                     call("list_skill_proposals", {}, "c3"),
                     answer("done")])
    results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert "list_skill_proposals" in str(results[0].content) and "not a valid tool" in str(results[0].content)
    assert results[2].name == "list_skill_proposals" and "not a valid tool" not in str(results[2].content)


def test_a_failing_tool_becomes_an_error_result(monkeypatch):
    def boom():
        """Raise."""
        raise RuntimeError("disk gone")
    monkeypatch.setattr(labtools, "CORE_TOOLS", [boom, *labtools.CORE_TOOLS])
    state, _ = _run([call("boom"), answer("handled")])
    assert _tool_results(state)["boom"] == "Error: RuntimeError: disk gone"
    assert state["messages"][-1].content == "handled"


def test_an_exact_repeat_is_refused_after_two_runs():
    replies = [call("list_protocols", {}, f"c{i}") for i in range(3)] + [answer("stop")]
    state, _ = _run(replies)
    results = [str(m.content) for m in state["messages"] if isinstance(m, ToolMessage)]
    assert results[0] == results[1] and not results[0].startswith("Error")
    assert results[2].startswith("Error: this exact list_protocols call already ran 2 times")


def test_the_agent_writes_only_under_output():
    state, _ = _run([call("write_file", {"file_path": "/skills/topics/x/SKILL.md", "content": "x"}, "w1"),
                     call("write_file", {"file_path": "/output/reports/r.md", "content": "# R"}, "w2"),
                     answer("ok")])
    results = [str(m.content) for m in state["messages"] if isinstance(m, ToolMessage)]
    assert "ermission" in results[0] or "denied" in results[0].lower()
    assert (data_root() / "output" / "reports" / "r.md").read_text() == "# R"


def test_delegation_returns_only_the_subagents_summary():
    state, model = _run([call("task", {"subagent_type": "literature-researcher",
                                       "description": "Evidence on cluster size and survival."}, "t1"),
                         answer("Evidence summary: size matters (PMID 1)."),
                         answer("Final answer citing PMID 1.")])
    results = _tool_results(state)
    assert results["task"].strip() == "Evidence summary: size matters (PMID 1)."
    assert state["messages"][-1].content == "Final answer citing PMID 1."
    sub_system = _system_text(model, 1)
    assert "literature researcher of Agentic Lab" in sub_system


def test_subagents_are_loaded_from_their_files():
    specs = {s["name"]: s for s in load_subagent_specs(["/skills/topics/"])}
    assert set(specs) == {"literature-researcher", "morphology-analyst", "data-analyst", "report-writer",
                          "protocol-reviewer", "subtype-namer", "general-purpose"}   # general-purpose: deepagents'
    assert [f.__name__ for f in specs["subtype-namer"]["tools"]] == [
        "run_python", "run_skill_script", "read_protocol", "read_document"]
    assert [f.__name__ for f in specs["literature-researcher"]["tools"]] == [
        "search_sources", "fetch_pubmed_abstracts", "read_document"]
    for spec in specs.values():
        assert spec["system_prompt"] and spec["description"] and any(
            isinstance(m, guards.ToolGuard) for m in spec["middleware"])


def test_an_unknown_subagent_tool_is_reported(tmp_path, monkeypatch):
    (tmp_path / "x.md").write_text("---\nname: x\ndescription: d\ntools: [nope]\n---\nprompt\n")
    monkeypatch.setenv("AGENTIC_LAB_SUBAGENTS_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="unknown tools"):
        load_subagent_specs([])


def test_memory_capture_runs_after_the_turn(monkeypatch):
    seen = {}

    def capture(messages, agent_name):
        seen["n"], seen["agent"] = len(messages), agent_name

    monkeypatch.setattr("memory.capture_interaction", capture)
    _run([answer("ok")], extract_memories=True)
    assert seen == {"n": 2, "agent": "MolAgent"}


def test_a_checkpointer_keeps_the_conversation():
    from langgraph.checkpoint.memory import InMemorySaver

    model = ScriptedChatModel(replies=[answer("first"), answer("second")])
    agent = create_molagent_skill_agent(model, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t"}}
    with use_session(new_session()):
        agent.invoke({"messages": [{"role": "user", "content": "one"}]}, config)
        state = agent.invoke({"messages": [{"role": "user", "content": "two"}]}, config)
    assert [m.content for m in state["messages"]] == ["one", "first", "two", "second"]


def test_the_run_limit_stops_a_looping_model(monkeypatch):
    monkeypatch.setenv("AGENTIC_LAB_MAX_MODEL_CALLS", "4")
    replies = [call("read_protocol", {"name": f"p{i}.md"}, f"c{i}") for i in range(10)]
    state, model = _run(replies)
    assert len(model.prompts) == 4
    assert len(state["messages"]) < 12


def test_a_used_up_tool_budget_asks_for_the_answer(monkeypatch):
    monkeypatch.setenv("AGENTIC_LAB_MAX_TOOL_CALLS", "2")
    replies = [call("read_protocol", {"name": f"p{i}.md"}, f"c{i}") for i in range(2)] + [answer("final")]
    state, model = _run(replies)
    last_prompt = model.prompts[-1]
    assert last_prompt[-1].content == guards.WRAP_UP_SAVE           # MolAgent has save_protocol
    assert all("tool budget" not in str(m.content) for m in model.prompts[1])
    assert state["messages"][-1].content == "final"


def test_a_request_that_resends_refused_repeats_is_wrapped_up():
    """Qwen resends a call ToolGuard refused as it is; without a stop it loops to the model-call cap."""
    from langchain.agents.middleware.types import ModelRequest
    from langchain_core.messages import HumanMessage
    from langchain_core.tools import StructuredTool

    tools = [StructuredTool.from_function(labtools.run_python)]
    refused = "Error: this exact run_python call already ran 2 times and its results are above."
    messages = [HumanMessage("go")]
    for i in range(2):
        messages += [call("run_python", {"code": "print(1)"}, f"r{i}"),
                     ToolMessage(refused, tool_call_id=f"r{i}", name="run_python", status="error")]
    seen = []
    request = ModelRequest(model=ScriptedChatModel(replies=[answer("x")]), messages=messages[:3], tools=tools)
    guards.WrapUp(40).wrap_model_call(request, seen.append)
    assert seen[-1].tool_choice is None                              # one refusal: carry on
    guards.WrapUp(40).wrap_model_call(request.override(messages=messages), seen.append)
    assert seen[-1].tool_choice == "none" and seen[-1].messages[-1].content == guards.WRAP_UP_REPEATS


def test_the_wrap_up_turn_keeps_only_the_save_tool_until_it_has_run():
    from langchain.agents.middleware.types import ModelRequest
    from langchain_core.messages import HumanMessage
    from langchain_core.tools import StructuredTool

    tools = [StructuredTool.from_function(labtools.search_sources),
             StructuredTool.from_function(labtools.save_protocol)]
    used = [HumanMessage("go"), call("search_sources", {"query": "a"}, "c1"),
            ToolMessage("results", tool_call_id="c1", name="search_sources")]
    seen = []
    request = ModelRequest(model=ScriptedChatModel(replies=[answer("x")]), messages=used, tools=tools)
    guards.WrapUp(1).wrap_model_call(request, seen.append)
    assert [t.name for t in seen[-1].tools] == ["save_protocol"] and seen[-1].tool_choice is None
    assert seen[-1].messages[-1].content == guards.WRAP_UP_SAVE

    saved = used + [call("save_protocol", {"content": "# P"}, "c2"),
                    ToolMessage("Saved p.md", tool_call_id="c2", name="save_protocol")]
    guards.WrapUp(1).wrap_model_call(request.override(messages=saved), seen.append)
    assert seen[-1].tool_choice == "none" and seen[-1].messages[-1].content == guards.WRAP_UP

    guards.WrapUp(1).wrap_model_call(request.override(tools=tools[:1]), seen.append)
    assert seen[-1].tool_choice == "none" and seen[-1].messages[-1].content == guards.WRAP_UP


def test_the_lookup_budget_is_shared_by_the_request_and_withdraws_used_up_tools():
    from types import SimpleNamespace

    from langchain.agents.middleware.types import ModelRequest
    from langchain_core.tools import StructuredTool

    limits = {"searches": 2, "reads": 1}
    main, sub = guards.LookupBudget(limits, starts_request=True), guards.LookupBudget(limits)
    ran = []

    def look(agent, name, i):
        request = SimpleNamespace(tool_call={"name": name, "args": {"query": str(i)}, "id": f"c{i}"})
        return agent.wrap_tool_call(request, lambda r: ran.append(i) or ToolMessage("hits", tool_call_id=f"c{i}"))

    tools = [StructuredTool.from_function(f) for f in
             (labtools.search_sources, labtools.read_document, labtools.fetch_pubmed_abstracts)]
    offered = []
    request = ModelRequest(model=ScriptedChatModel(replies=[answer("x")]), messages=[], tools=tools)
    with use_session(new_session()):
        main.before_agent({}, None)
        look(main, "search_sources", 1)
        look(sub, "search_sources", 2)                    # a subagent's search counts too
        assert "searches budget (2)" in look(main, "search_sources", 3).content
        delegate = SimpleNamespace(tool_call={"name": "task", "id": "t1", "args": {
            "subagent_type": "literature-researcher", "description": "more parameters"}})
        assert "nothing left to search" in main.wrap_tool_call(delegate, lambda r: ran.append("task")).content
        sub.wrap_model_call(request, offered.append)
        assert [t.name for t in offered[-1].tools] == ["read_document", "fetch_pubmed_abstracts"]
        look(sub, "fetch_url", 4)                          # reads: full texts and web pages
        assert "reads budget (1)" in look(main, "read_document", 5).content
        look(main, "fetch_pubmed_abstracts", 6)            # abstracts are not counted
        sub.wrap_model_call(request, offered.append)
        assert [t.name for t in offered[-1].tools] == ["fetch_pubmed_abstracts"]
        assert ran == [1, 2, 4, 6]
        main.before_agent({}, None)                       # the next request starts again
        look(sub, "search_sources", 7)
        assert ran[-1] == 7


def test_a_search_repeating_an_earlier_one_in_other_words_is_refused_and_not_counted():
    from types import SimpleNamespace

    main, sub = guards.LookupBudget({"searches": 5}, starts_request=True), guards.LookupBudget({"searches": 5})
    ran = []

    def search(agent, query, sources="pubmed"):
        request = SimpleNamespace(tool_call={"name": "search_sources", "id": query,
                                             "args": {"query": query, "sources": sources}})
        return agent.wrap_tool_call(request, lambda r: ran.append(query) or ToolMessage("hits", tool_call_id=query))

    with use_session(new_session()):
        main.before_agent({}, None)
        search(main, "Keren-Shaul 2017 microglia progenitors hematopoietic Immunity")
        again = search(sub, "Keren-Shaul microglia progenitors hematopoietic Immunity 2017", "openalex")
        assert "repeats an earlier search" in again.content and "Not counted" in again.content
        search(sub, "iPSC microglia differentiation protocol", "protocols_io")
        search(main, "cortical neuron NGN2 induction doxycycline")
        assert ran == ["Keren-Shaul 2017 microglia progenitors hematopoietic Immunity",
                       "iPSC microglia differentiation protocol", "cortical neuron NGN2 induction doxycycline"]
        again = search(main, "iPSC microglia differentiation protocol protocols.io")      # a second repeat
        assert "Searches are now closed" in again.content
        assert "searches budget (5) is used up" in search(main, "an unrelated new topic").content
        main.before_agent({}, None)                       # the next request may search it again
        search(main, "Keren-Shaul microglia progenitors hematopoietic Immunity 2017")
        assert len(ran) == 4


def test_a_search_that_found_nothing_can_be_rephrased_with_broader_terms():
    """The vocabulary session (2026-11-03): four specific PubMed queries found nothing; search_sources advised
    fewer, broader terms; the shortened queries were refused as repeats and the searches closed."""
    from types import SimpleNamespace

    main = guards.LookupBudget({"searches": 10}, starts_request=True)
    ran = []

    def search(query, found):
        request = SimpleNamespace(tool_call={"name": "search_sources", "id": query, "args": {"query": query}})
        reply = (f"## pubmed\n1. PMID 1: a hit for {query}" if found else
                 f"## pubmed\nNo results for: {query}. Fewer, broader terms find more (2-4 key terms).")
        return main.wrap_tool_call(request, lambda r: ran.append(query) or ToolMessage(reply, tool_call_id=query))

    with use_session(new_session()):
        main.before_agent({}, None)
        search("embryoid body hollow core cystic lumen formation", found=False)
        broader = search("embryoid body hollow core cystic", found=True)              # rephrased: allowed
        assert "repeats an earlier search" not in broader.content
        again = search("embryoid body hollow cystic core", found=True)                 # this one found hits
        assert "repeats an earlier search" in again.content
        assert ran == ["embryoid body hollow core cystic lumen formation", "embryoid body hollow core cystic"]


def test_subagents_share_the_lookup_budget():
    specs = load_subagent_specs([], lookups={"searches": 5, "reads": 3})
    budgets = [m for s in specs for m in s["middleware"] if isinstance(m, guards.LookupBudget)]
    assert len(budgets) == len(specs)
    assert all(b.limits == {"searches": 5, "reads": 3} and not b.starts_request for b in budgets)


def test_the_guards_end_a_request_before_the_recursion_limit():
    from runtime.agent import RECURSION_LIMIT

    model = ScriptedChatModel(replies=[call("read_protocol", {"name": f"p{i}.md"}, f"c{i}") for i in range(80)])
    agent = create_molagent_skill_agent(model)
    with use_session(new_session()):
        agent.invoke({"messages": [{"role": "user", "content": "go"}]}, {"recursion_limit": RECURSION_LIMIT})
    assert len(model.prompts) == 60                                   # the default model-call cap


def test_importing_the_entry_points_does_not_load_langgraph():
    code = ("import sys, molagent, molagent.models, runtime.providers; "
            "print([m for m in sys.modules if m.split('.')[0] in ('langgraph', 'deepagents')])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1] / "src")
    assert out.stdout.strip() == "[]", out.stdout + out.stderr


# --- citation grounding ----------------------------------------------------------------------------

def _seed_literature(store, returned=(), read=()):
    store["literature_ids"], store["literature_read"] = set(returned), set(read)
    return store


def test_cited_pmids_are_read_from_pmid_labels_only():
    text = "DMEM (Gibco, 11965092). Size matters (PMID 31564483; PMIDs: 1234567, 7654321 and 2345678)."
    assert guards.cited_pmids(text) == {"31564483", "1234567", "7654321", "2345678"}


def test_an_unreturned_pmid_sends_the_model_back_once():
    store = _seed_literature(new_session(), returned={"1111111"}, read={"1111111"})
    state, model = _run([answer("Evidence (PMID 1111111, PMID 9999999)."),
                         answer("Evidence (PMID 1111111).")], store=store)
    assert guards.CITATION_CHECK in str(model.prompts[1][-1].content)
    assert "9999999" in str(model.prompts[1][-1].content)
    assert state["messages"][-1].content == "Evidence (PMID 1111111)."


def test_a_pmid_cited_from_a_title_alone_must_be_read_first():
    store = _seed_literature(new_session(), returned={"2222222"}, read=set())
    _, model = _run([answer("Claim (PMID 2222222)."), answer("Claim, checked (PMID 2222222).")], store=store)
    assert "fetch_pubmed_abstracts" in str(model.prompts[1][-1].content)


def test_a_second_failure_is_flagged_in_the_answer():
    store = _seed_literature(new_session())
    state, model = _run([answer("Made up (PMID 3333333).")], store=store)
    assert len(model.prompts) == 2
    assert state["messages"][-1].content.endswith("Unverified citations (not returned or not read by a "
                                                  "literature tool): PMID 3333333")


def test_grounded_answers_and_catalog_numbers_pass_untouched():
    store = _seed_literature(new_session(), returned={"4444444"}, read={"4444444"})
    state, model = _run([answer("Matrigel (Corning 3542770) helps (PMID 4444444).")], store=store)
    assert len(model.prompts) == 1 and "Unverified" not in state["messages"][-1].content
