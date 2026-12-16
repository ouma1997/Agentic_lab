"""MolAgent: one agent, built with deepagents on LangGraph.

    tools       labtools.CORE_TOOLS (lab state and code), plus deepagents' file tools, a to-do
                list and `task`, which delegates to subagents
    skills      /skills/topics and /skills/projects, disclosed progressively; a skill's
                include_tools appear only after the skill is read
    subagents   subagents/*.md (runtime.subagents)
    files       the agent sees the lab's data folder as "/" and the skills as "/skills/"; it may
                write only under /output/
    middleware  lab context, guardrails, per-run limits, optional memory capture

The result is a LangGraph CompiledStateGraph (invoke / stream / checkpointer), the interface the
AR gateway's chat runner drives.
"""

from __future__ import annotations

import os

from deepagents import create_deep_agent
from deepagents.backends.composite import CompositeBackend
from deepagents.backends.filesystem import FilesystemBackend
from deepagents.middleware.filesystem import FilesystemPermission
from deepagents.middleware.skills import SkillsMiddleware
from langchain.agents.middleware import ToolCallLimitMiddleware

import labtools
from labtools.evolution import skills_root
from runtime.guards import CitationGuard, LabContext, LookupBudget, MemoryCapture, ToolGuard, limits
from runtime.providers import get_llm_model
from runtime.subagents import load_subagent_specs
from utils.session_artifacts import data_root

SKILL_SOURCES = ["/skills/topics/", "/skills/projects/"]
WRITE_ONLY_OUTPUT = [FilesystemPermission(operations=["write"], paths=["/output/**"], mode="allow"),
                     FilesystemPermission(operations=["write"], paths=["/**"], mode="deny")]
#: LangGraph recursion limit for a request: a backstop only; the guards' limits end a request. Each
#: model call takes about 7 graph steps (middleware nodes, tools), so 200 cut requests off at ~28 calls.
RECURSION_LIMIT = 1000

SYSTEM_PROMPT = """You are MolAgent, the agent of Agentic Lab. You work with researchers on cell and
organoid experiments: at the desk, and at the bench through their AR glasses, where the
ObserverVision agent watches the work and shares the live bench state with you.

How you work:
- Skills hold the lab's know-how: methods under /skills/topics/ and research projects under
  /skills/projects/. When a task matches a skill, read its SKILL.md first and follow it. A
  skill's tools appear once you have read it.
- Your own tools cover the lab's state (protocols, memory, the live bench state) and running
  Python. You can read any file under / and write only under /output/.
- When a subtask would flood your context (many papers, many images, a long multi-file
  analysis, a long report), delegate it with `task` to the matching subagent. Give it a
  complete brief, because it sees nothing else. It returns a summary.
- Simple questions get direct answers without tools.

Rules:
- Report only results that tools returned. Cite files, PMIDs and sessions. Label assumptions
  and estimates as such.
- Never edit skills. When results show a skill is missing a rule or is wrong, propose a
  change (skill-evolution); a researcher reviews it.
- Keep lasting findings in the lab memory (store_lab_memory). Check it (search_lab_memory)
  before planning work on a protocol.
- At the bench, answer briefly; the lab context says when."""


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def build_agent(model=None, *, checkpointer=None, extract_memories: bool = False,
                system_prompt: str | None = None, name: str = "molagent"):
    """Build MolAgent. `model` defaults to runtime.providers.get_llm_model() (the local Qwen)."""
    model = model or get_llm_model()
    backend = CompositeBackend(
        default=FilesystemBackend(root_dir=data_root(), virtual_mode=True),
        routes={"/skills/": FilesystemBackend(root_dir=skills_root(), virtual_mode=True)},
        artifacts_root="/output/agent_artifacts",
    )
    lookups = {"searches": _int_env("AGENTIC_LAB_MAX_SEARCHES", 8),
               "reads": _int_env("AGENTIC_LAB_MAX_READS", 6)}
    middleware = [
        SkillsMiddleware(backend=backend, sources=SKILL_SOURCES, tools=labtools.SKILL_TOOLS),
        LabContext(),
        ToolGuard(),
        LookupBudget(lookups, starts_request=True),
        CitationGuard(),
        *limits(_int_env("AGENTIC_LAB_MAX_MODEL_CALLS", 60), _int_env("AGENTIC_LAB_MAX_TOOL_CALLS", 40)),
        ToolCallLimitMiddleware(tool_name="task", run_limit=4, exit_behavior="continue"),
    ]
    if extract_memories:
        middleware.append(MemoryCapture())
    return create_deep_agent(
        model=model,
        tools=labtools.CORE_TOOLS,
        system_prompt=SYSTEM_PROMPT + (f"\n\n{system_prompt}" if system_prompt else ""),
        middleware=middleware,
        subagents=load_subagent_specs(SKILL_SOURCES, WRITE_ONLY_OUTPUT, lookups=lookups),
        backend=backend,
        permissions=WRITE_ONLY_OUTPUT,
        checkpointer=checkpointer,
        name=name,
    )
