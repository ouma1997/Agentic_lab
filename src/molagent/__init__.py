"""MolAgent, Agentic Lab's agent. The implementation is runtime.agent.

create_molagent_skill_agent is part of the AR gateway's contract (server/molagent_runner.py).
The agent is built lazily so importing this package never pulls in LangGraph.
"""

from __future__ import annotations

from typing import Any


def create_molagent_skill_agent(model: Any = None, checkpointer: Any = None,
                                extract_memories: bool | None = None, **kwargs: Any):
    """Build MolAgent (a LangGraph CompiledStateGraph) on `model` (default: the local Qwen)."""
    from runtime.agent import build_agent

    return build_agent(model, checkpointer=checkpointer, extract_memories=bool(extract_memories), **kwargs)


__all__ = ["create_molagent_skill_agent"]
