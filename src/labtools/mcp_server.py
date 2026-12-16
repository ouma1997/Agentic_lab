"""Agentic Lab's tools as an MCP server, for any agent harness (the desk UI, Claude Code, Codex...).

    python -m labtools.mcp_server                      # stdio, for any MCP client
    python -m labtools.mcp_server --http --port 8766   # streamable HTTP

The tools are the same plain functions MolAgent binds (labtools), less those that only make sense
inside one process (EXCLUDED).
"""

from __future__ import annotations

import argparse
import functools
import json
import time
from collections import defaultdict

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

import labtools
from core.session import new_session, set_session

INSTRUCTIONS = """Agentic Lab's lab tools: the protocol library, research projects and their lab
protocols, the lab memory, search over literature and lab databases, analysis code, skill scripts, and skill evolution. The lab's know-how
is in the skills/ folder (Agent Skills): read the matching SKILL.md before a task. Never call
review_skill_proposal unless the researcher has just approved or rejected that proposal."""

READ_ONLY = {"list_protocols", "read_protocol", "list_projects", "read_project", "search_lab_memory", "search_sources",
             "fetch_pubmed_abstracts", "read_document", "fetch_url", "list_skill_proposals"}
# The bench state lives in the AR gateway's process. The server's one session is shared by every desk
# session, so "the active protocol" means nothing there: desk work follows its project's protocol.
EXCLUDED = {"get_observer_vision_state", "activate_protocol"}


REPEATS, WINDOW_S = 2, 600


def no_loops(fn):
    """The desk's agent loop has no repeat guard (MolAgent has runtime.guards.ToolGuard), and a model
    can circle through the same calls: an exact call that already ran twice in the last ten minutes is
    refused, and the model is told its results are above."""
    history: dict[str, list[float]] = defaultdict(list)

    @functools.wraps(fn)
    def call(*args, **kwargs):
        key, now = json.dumps([args, kwargs], sort_keys=True, default=str), time.monotonic()
        history[key] = [at for at in history[key] if now - at < WINDOW_S]
        if len(history[key]) >= REPEATS:
            return (f"Error: this exact {fn.__name__} call already ran {len(history[key])} times in the last "
                    "minutes and its results are above. Use them, change the arguments (read_document: another "
                    "part, or a query), or give your answer.")
        history[key].append(now)
        return fn(*args, **kwargs)
    return call


def build_server() -> MCPServer:
    server = MCPServer(name="agentic-lab", instructions=INSTRUCTIONS)
    for fn in labtools.CORE_TOOLS + labtools.SKILL_TOOLS:
        if fn.__name__ not in EXCLUDED:
            server.add_tool(no_loops(fn), annotations=ToolAnnotations(readOnlyHint=fn.__name__ in READ_ONLY))
    for fn in labtools.HUMAN_TOOLS:     # a harness should ask the researcher before running these
        server.add_tool(no_loops(fn), annotations=ToolAnnotations(destructiveHint=True))
    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m labtools.mcp_server")
    parser.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)
    set_session(new_session())          # one lab session for the server's lifetime
    server = build_server()
    if args.http:
        server.run(transport="streamable-http", port=args.port)
    else:
        server.run(transport="stdio")


if __name__ == "__main__":
    main()
