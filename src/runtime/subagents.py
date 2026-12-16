"""Subagents are content: subagents/<name>.md, front matter plus a system prompt.

    ---
    name: literature-researcher
    description: when the main agent should delegate to it
    tools: [search_sources, fetch_pubmed_abstracts]  # labtools function names
    model: local:qwen3.8-27b                         # optional "provider:model"; default: inherit
    ---
    System prompt ...

The main agent delegates with the `task` tool. Each subagent runs in its own context with its
own tools, reads skills like the main agent, and returns only its final message.
subagents/general-purpose.md replaces deepagents' built-in general-purpose subagent, which would
otherwise run without guards.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

import labtools
from runtime.guards import CitationGuard, LookupBudget, ToolGuard, limits
from runtime.providers import model_from_spec
from utils.session_artifacts import repo_root

SUBAGENT_MODEL_CALLS = 30
SUBAGENT_TOOL_CALLS = 16


def subagents_root() -> Path:
    configured = os.getenv("AGENTIC_LAB_SUBAGENTS_ROOT")
    return Path(configured).expanduser().resolve() if configured else repo_root() / "subagents"


def load_subagent_specs(skill_sources: list[str], permissions: list | None = None, *,
                        lookups: dict[str, int] | None = None) -> list[dict[str, Any]]:
    """deepagents SubAgent dicts for every subagents/*.md.

    Each gets its own guards and limits: deepagents gives subagents none of their own (their
    recursion limit is fixed at 9999), and a looping subagent otherwise runs for minutes. The
    look-up budget (`lookups`, searches and reads) is MolAgent's, shared: a subagent's look-ups
    count against the request's.
    """
    by_name = {f.__name__: f for f in labtools.CORE_TOOLS + labtools.SKILL_TOOLS}
    specs = []
    for path in sorted(subagents_root().glob("*.md")):
        _, front, body = path.read_text(encoding="utf-8").split("---", 2)
        meta = yaml.safe_load(front)
        unknown = [t for t in meta.get("tools", []) if t not in by_name]
        if unknown:
            raise ValueError(f"{path.name}: unknown tools {unknown}")
        spec = {
            "name": meta["name"],
            "description": meta["description"],
            "system_prompt": body.strip(),
            "tools": [by_name[t] for t in meta.get("tools", [])],
            "skills": skill_sources,
            "middleware": [ToolGuard(), LookupBudget(lookups or {}), CitationGuard(),
                           *limits(SUBAGENT_MODEL_CALLS, SUBAGENT_TOOL_CALLS)],
        }
        if permissions:
            spec["permissions"] = permissions
        if meta.get("model"):
            spec["model"] = model_from_spec(meta["model"])
        specs.append(spec)
    return specs
