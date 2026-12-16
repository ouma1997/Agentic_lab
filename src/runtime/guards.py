"""Agent middleware: guardrails and lab context, shared by MolAgent and its subagents.

    ToolGuard        every tool call returns a result: exceptions become error messages, and an
                     exact repeat of a call that already ran is refused instead of executed
    LabContext       adds the session's lab state (the project persona or active protocol, live AR
                     bench summary, answer style) to the system prompt of every model call
    WrapUp           once a request has used its tool budget, asks for the final answer and stops
                     tool calls (a limit message alone is ignored by Qwen), except one save of the
                     protocol
    LookupBudget     fixed numbers of literature searches and reads per request, shared with the
                     subagents; a search that repeats an earlier one in other words is refused
    CitationGuard    an answer may cite only PMIDs a literature tool returned, and only after their
                     abstracts were read; otherwise the model is sent back once to fix it
    MemoryCapture    after a run, extracts durable findings into the lab memory (optional)
    limits(...)      WrapUp plus a hard cap on model calls
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.middleware.types import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphBubbleUp

from core.session import app_session
from utils.session_artifacts import data_root

PROTOCOL_CHARS = 12000


def _key(call: dict) -> str:
    return call["name"] + json.dumps(call.get("args") or {}, sort_keys=True, default=str)


class ToolGuard(AgentMiddleware):
    """Turn tool exceptions into error results and refuse exact repeats."""

    def __init__(self, max_repeats: int = 2):
        super().__init__()
        self.max_repeats = max_repeats

    def wrap_tool_call(self, request, handler):
        call = request.tool_call
        key = _key(call)
        earlier = sum(1 for m in (request.state or {}).get("messages", [])
                      if isinstance(m, AIMessage)
                      for c in (m.tool_calls or []) if c.get("id") != call.get("id") and _key(c) == key)
        if earlier >= self.max_repeats:
            return ToolMessage(
                content=(f"Error: this exact {call['name']} call already ran {earlier} times and its "
                         "results are above. Use them, change the arguments, or give your answer."),
                tool_call_id=call["id"], name=call["name"], status="error")
        try:
            return handler(request)
        except GraphBubbleUp:            # interrupts and other control flow must pass through
            raise
        except Exception as exc:
            return ToolMessage(content=f"Error: {type(exc).__name__}: {exc}",
                               tool_call_id=call["id"], name=call["name"], status="error")


def lab_context() -> str:
    """The session's lab state as a prompt section ('' when there is none)."""
    parts = []
    name = app_session.get("current_protocol_filename")
    text = app_session.get("current_protocol_text")
    if app_session.get("project"):                     # the project's protocol is the persona
        from labtools.projects import persona

        parts.append(persona(app_session.get("project")))
    elif text:
        clipped = text if len(text) <= PROTOCOL_CHARS else text[:PROTOCOL_CHARS] + "\n[... use read_protocol() for the rest]"
        parts.append(f"## Active protocol: {name or 'unnamed'}\n\n{clipped}")
    uploads = app_session.get("uploaded_file_details") or {}
    if uploads:
        parts.append("## Files the researcher uploaded\n" + "\n".join(
            f"- {name}: {_agent_path((info or {}).get('path', ''))}" for name, info in uploads.items()))
    for key in ("general_chat_context_summary", "observer_live_context", "ar_answer_style"):
        value = app_session.get(key)
        if value:
            parts.append(str(value))
    return "\n\n".join(parts)


def _agent_path(path: str) -> str:
    """A real path as the agent's file tools see it (the data folder is mounted at /)."""
    try:
        return "/" + Path(path).resolve().relative_to(data_root()).as_posix()
    except (ValueError, OSError):
        return path


class LabContext(AgentMiddleware):
    """Append the live lab context to the system message of each model call.

    Read at call time, not stored in agent state: during a minutes-long run the bench state the
    AR gateway publishes keeps changing.
    """

    def wrap_model_call(self, request, handler):
        context = lab_context()
        if not context:
            return handler(request)
        base = request.system_message.content if request.system_message is not None else ""
        if not isinstance(base, str):
            base = "\n".join(b.get("text", "") for b in base if isinstance(b, dict))
        return handler(request.override(system_message=SystemMessage(content=f"{base}\n\n# Lab context\n\n{context}")))


_PMID_LIST = re.compile(r"PMIDs?\s*[:#]?\s*((?:\d{6,8}(?:\s*(?:,|;|and|&|/)\s*)?)+)", re.I)
CITATION_CHECK = "Citation check:"


def cited_pmids(text: str) -> set[str]:
    """PMIDs written as such ("PMID 123", "PMIDs: 1, 2 and 3"); other numbers are ignored."""
    return {pmid for match in _PMID_LIST.finditer(text) for pmid in re.findall(r"\d{6,8}", match.group(1))}


class CitationGuard(AgentMiddleware):
    """Check every final answer's PMIDs against what the literature tools returned and read.

    One correction round per request; after that, remaining problems are flagged in the answer.
    """

    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime) -> dict[str, Any] | None:
        messages = state.get("messages", [])
        last = messages[-1] if messages else None
        if not isinstance(last, AIMessage) or last.tool_calls or not isinstance(last.content, str):
            return None
        cited = cited_pmids(last.content)
        if not cited:
            return None
        from labtools.literature import cited_sources

        returned, read = cited_sources()
        unknown, unread = sorted(cited - returned), sorted((cited & returned) - read)
        if not unknown and not unread:
            return None
        start = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)
                     and not str(m.content).startswith(CITATION_CHECK)), default=-1)
        if any(isinstance(m, HumanMessage) and str(m.content).startswith(CITATION_CHECK) for m in messages[start + 1:]):
            note = "\n\n> Unverified citations (not returned or not read by a literature tool): PMID " + \
                   ", ".join(unknown + unread)
            return {"messages": [AIMessage(content=last.content + note, id=last.id)]}
        problems = []
        if unknown:
            problems.append(f"PMID {', '.join(unknown)} were not returned by any literature tool in this "
                            "session: remove them, or find them with search_sources first")
        if unread:
            problems.append(f"PMID {', '.join(unread)} were cited from search results only: read them with "
                            "fetch_pubmed_abstracts or read_document and keep only claims they support")
        return {"messages": [HumanMessage(content=f"{CITATION_CHECK} {'; '.join(problems)}. "
                                                  "Then give the corrected answer.")],
                "jump_to": "model"}


class MemoryCapture(AgentMiddleware):
    """After a run, extract durable findings from the conversation into the lab memory."""

    def __init__(self, agent_name: str = "MolAgent"):
        super().__init__()
        self.agent_name = agent_name

    def after_agent(self, state, runtime) -> dict[str, Any] | None:
        try:
            from memory import capture_interaction

            capture_interaction(state.get("messages", []), self.agent_name)
        except Exception:
            pass
        return None


WRAP_UP = "The tool budget for this request is used up. Write your final answer now from the results above."
WRAP_UP_REPEATS = ("You resent tool calls that were refused as exact repeats. Stop calling tools and write your final "
                   "answer now from the results above.")
#: Refused exact repeats in a request after which it is wrapped up: Qwen resends a refused call as it is,
#: and without this a request loops until its model-call cap.
REFUSED_REPEATS = 2
REFUSED = "Error: this exact "
WRAP_UP_SAVE = ("The tool budget for this request is used up. If the request was for a protocol, save it "
                "now with the tool that is left; then write your final answer from the results above.")
#: Tools that keep a request's result. They stay available in the wrap-up turn until one has run.
SAVE_TOOLS = ("save_protocol", "update_project_protocol", "create_project")


def _tool_name(tool) -> str:
    if isinstance(tool, dict):
        return tool.get("name") or tool.get("function", {}).get("name", "")
    return getattr(tool, "name", "")


class WrapUp(AgentMiddleware):
    """After `tool_budget` tool results in the current request, or REFUSED_REPEATS refused exact
    repeats (ToolGuard), ask for the answer without tools.

    Counts tool results since the latest user message, so earlier turns of a conversation do
    not use up the budget. The save tools (SAVE_TOOLS) stay until one has run: told to finish,
    Qwen writes the protocol into a save call, and with tools off vLLM's tool parser drops that
    call, protocol and all, leaving an empty answer.
    """

    def __init__(self, tool_budget: int):
        super().__init__()
        self.tool_budget = tool_budget

    def wrap_model_call(self, request, handler):
        messages = request.messages
        start = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1) + 1
        results = [m for m in messages[start:] if isinstance(m, ToolMessage)]
        looping = sum(str(m.content).startswith(REFUSED) for m in results) >= REFUSED_REPEATS
        if len(results) >= self.tool_budget or looping:
            saved = any(m.name in SAVE_TOOLS for m in results)
            keep = [] if saved else [t for t in request.tools or [] if _tool_name(t) in SAVE_TOOLS]
            note = WRAP_UP_SAVE if keep else WRAP_UP_REPEATS if looping else WRAP_UP
            changes = {"messages": [*messages, HumanMessage(content=note)]}
            if keep:
                changes["tools"] = keep
            elif request.tools:
                changes["tool_choice"] = "none"
            request = request.override(**changes)
        return handler(request)


#: Literature look-ups with a per-request budget: searches, and reads of full texts and web pages.
#: Abstracts (fetch_pubmed_abstracts) are not counted: they are short and needed to cite a paper.
LOOKUPS = {"searches": ("search_sources",), "reads": ("read_document", "fetch_url")}
#: Subagents whose work is look-ups: delegating to one is refused once the searches are used up.
LOOKUP_SUBAGENTS = ("literature-researcher",)
_lookup_lock = threading.Lock()
#: A search sharing this fraction of its words with an earlier one (Jaccard) repeats it.
SAME_SEARCH = 0.6
#: Refused repeats after which a request's searches are closed (Qwen keeps resending a refused one).
REPEATS_ALLOWED = 2


def _lookup_kind(name: str) -> str | None:
    return next((kind for kind, tools in LOOKUPS.items() if name in tools), None)


def _found_nothing(result) -> bool:
    """A search_sources result in which no source returned anything: every block says 'No results' or failed."""
    blocks = str(getattr(result, "content", "") or "").split("## ")[1:]
    return bool(blocks) and all("No results for" in b or "\nError:" in b for b in blocks)


def _repeated_search(call: dict) -> str | None:
    """The earlier search of this request that `call` repeats in other words; else None, and the
    search is recorded."""
    query = str((call.get("args") or {}).get("query", ""))
    words = set(re.findall(r"\w{3,}", query.lower()))
    earlier = app_session.get("search_words_this_request") or []
    for before, seen in earlier:
        if words and len(words & seen) / len(words | seen) >= SAME_SEARCH:
            return before
    app_session["search_words_this_request"] = [*earlier, (query, words)]
    return None


class LookupBudget(AgentMiddleware):
    """At most `limits[kind]` look-ups of each kind (LOOKUPS) per request, shared by MolAgent and
    its subagents.

    The agent picks the sources; one search over several of them counts once. MolAgent's instance
    (`starts_request`) resets the counts when a request starts. Once a kind is used up, its tools
    are withdrawn from the model (a refusal alone is ignored by Qwen), and a call beyond it
    (several in one turn) is refused. Qwen still calls a withdrawn tool by the name it read in a
    skill, so a literature subagent started after the searches are used up only collects
    refusals: delegating to one (LOOKUP_SUBAGENTS) is refused too. Qwen also rephrases a search
    for a paper that did not come up, in another source or word order, until the budget is gone:
    a search repeating an earlier one of the request (SAME_SEARCH) is refused and not counted. Qwen
    resends a refused search as it is, so after REPEATS_ALLOWED refused repeats the searches are
    closed: used up, and withdrawn. A search that found nothing in any source is not one to repeat:
    rephrasing it with fewer, broader terms (as search_sources advises) is allowed.
    """

    def __init__(self, limits: dict[str, int], *, starts_request: bool = False):
        super().__init__()
        self.limits = limits
        self.starts_request = starts_request

    def before_agent(self, state, runtime) -> dict[str, Any] | None:
        if self.starts_request:
            for kind in LOOKUPS:
                app_session[f"{kind}_this_request"] = 0
            app_session["search_words_this_request"] = []
            app_session["search_repeats_this_request"] = 0
        return None

    def _used_up(self, kind: str) -> bool:
        return app_session.get(f"{kind}_this_request", 0) >= self.limits.get(kind, 10**9)

    def wrap_model_call(self, request, handler):
        if request.tools and any(self._used_up(kind) for kind in LOOKUPS):
            request = request.override(tools=[t for t in request.tools
                                              if not self._used_up(_lookup_kind(_tool_name(t)) or "")])
        return handler(request)

    def wrap_tool_call(self, request, handler):
        call = request.tool_call
        subagent = (call.get("args") or {}).get("subagent_type") if call["name"] == "task" else None
        if subagent in LOOKUP_SUBAGENTS and self._used_up("searches"):
            return ToolMessage(
                content=(f"Error: this request's searches budget ({self.limits['searches']}) is used up, so "
                         f"the {subagent} has nothing left to search. Work from the results above."),
                tool_call_id=call["id"], name=call["name"], status="error")
        if kind := _lookup_kind(call["name"]):
            with _lookup_lock:
                if self._used_up(kind):
                    return ToolMessage(
                        content=(f"Error: this request's {kind} budget ({self.limits[kind]}) is used up. "
                                 "Work from the results above."),
                        tool_call_id=call["id"], name=call["name"], status="error")
                if kind == "searches" and (before := _repeated_search(call)):
                    repeats = app_session.get("search_repeats_this_request", 0) + 1
                    app_session["search_repeats_this_request"] = repeats
                    if repeats >= REPEATS_ALLOWED:          # close the searches: the tool is withdrawn
                        app_session["searches_this_request"] = self.limits.get("searches", 0)
                    closed = " Searches are now closed for this request." if repeats >= REPEATS_ALLOWED else ""
                    return ToolMessage(
                        content=(f"Error: this repeats an earlier search in other words ({before!r}); what did "
                                 "not come up then will not come up now. Work from the results above or "
                                 f"search for something else. (Not counted.){closed}"),
                        tool_call_id=call["id"], name=call["name"], status="error")
                app_session[f"{kind}_this_request"] = app_session.get(f"{kind}_this_request", 0) + 1
        result = handler(request)
        if _lookup_kind(call["name"]) == "searches" and _found_nothing(result):
            query = str((call.get("args") or {}).get("query", ""))
            with _lookup_lock:
                seen = app_session.get("search_words_this_request") or []
                app_session["search_words_this_request"] = [s for s in seen if s[0] != query]
        return result


def limits(model_calls: int, tool_calls: int) -> list[AgentMiddleware]:
    """Per-request caps: a tool budget that ends in an answer, and a hard stop on model calls."""
    return [WrapUp(tool_calls), ModelCallLimitMiddleware(run_limit=model_calls, exit_behavior="end")]
