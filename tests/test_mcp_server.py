"""The MCP server: labtools for any agent harness (the desk UI connects to it over stdio)."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import labtools
from core.session import new_session, use_session
from labtools.mcp_server import build_server

SRC = Path(__file__).resolve().parents[1] / "src"


def test_the_server_offers_the_lab_tools_but_not_the_bench_state():
    tools = {t.name: t for t in asyncio.run(build_server().list_tools())}
    expected = {f.__name__ for f in labtools.CORE_TOOLS + labtools.SKILL_TOOLS + labtools.HUMAN_TOOLS}
    assert set(tools) == expected - {"get_observer_vision_state", "activate_protocol"}   # process-local
    assert tools["review_skill_proposal"].annotations.destructive_hint is True
    assert tools["search_sources"].annotations.read_only_hint is True
    assert "name" in tools["read_protocol"].input_schema["properties"]


def test_an_exact_call_that_already_ran_twice_is_refused():
    """The desk's loop has no repeat guard of its own: a model circling through the same calls stops."""
    server = build_server()
    with use_session(new_session()):
        runs = [asyncio.run(server.call_tool("list_protocols", {})).content[0].text for _ in range(3)]
        other = asyncio.run(server.call_tool("read_protocol", {"name": "nope.md"})).content[0].text
    assert not runs[0].startswith("Error") and not runs[1].startswith("Error")
    assert runs[2].startswith("Error: this exact list_protocols call already ran 2 times")
    assert "no protocol named" in other                                   # other arguments still run


def test_calls_share_one_lab_session():
    server = build_server()
    with use_session(new_session()):
        saved = asyncio.run(server.call_tool("save_protocol", {"content": "# MCP protocol\n\n1. Step."}))
        active = asyncio.run(server.call_tool("read_protocol", {}))
    assert "Active protocol" in saved.content[0].text
    assert "# MCP protocol" in active.content[0].text


def test_a_harness_can_connect_over_stdio(tmp_path):
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    params = StdioServerParameters(
        command=sys.executable, args=["-m", "labtools.mcp_server"], cwd=str(SRC),
        env={**os.environ, "PYTHONPATH": str(SRC), "AGENTIC_LAB_DATA_ROOT": str(tmp_path)})

    async def session():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as client:
                await client.initialize()
                names = {t.name for t in (await client.list_tools()).tools}
                result = await client.call_tool("list_protocols", {})
                return names, result.content[0].text

    names, text = asyncio.run(asyncio.wait_for(session(), timeout=60))
    assert {"save_protocol", "propose_skill_update", "run_skill_script"} <= names
    assert text == "No protocols saved yet."
