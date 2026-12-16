"""Talk to MolAgent in a terminal: the same agent the AR glasses use, without a UI.

    cd src
    python -m runtime.cli                              # interactive; empty line or Ctrl-D quits
    python -m runtime.cli "What does the active protocol need for day 3?"
    python -m runtime.cli --project neuron-astrocyte-co-culture     # work in a project (its persona)
    python -m runtime.cli --protocol ipsc_culture_protocol.md --provider local --model qwen3.8-27b-thinking

Tool calls are printed as they happen; the conversation is kept across turns.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid

from langgraph.checkpoint.memory import InMemorySaver

from core.session import new_session, set_session
from labtools.projects import load_into_session
from labtools.protocols import activate_protocol
from runtime.agent import RECURSION_LIMIT, build_agent
from runtime.providers import get_llm_model


def _turn(agent, text: str, config: dict) -> str:
    answer = ""
    for update in agent.stream({"messages": [{"role": "user", "content": text}]}, config,
                               stream_mode="updates", subgraphs=True):
        namespace, chunk = update
        where = "  [subagent] " if namespace else "  "
        for node in (chunk or {}).values():
            messages = node.get("messages", []) if isinstance(node, dict) else []
            for message in messages if isinstance(messages, list) else []:
                for call in getattr(message, "tool_calls", None) or []:
                    print(f"{where}-> {call['name']}({json.dumps(call.get('args', {}))[:160]})", flush=True)
                if message.type == "tool":
                    print(f"{where}<- {message.name}: {str(message.content)[:160]!r}", flush=True)
                elif message.type == "ai" and message.content and not message.tool_calls and not namespace:
                    answer = message.content if isinstance(message.content, str) else json.dumps(message.content)
    return answer


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m runtime.cli")
    parser.add_argument("question", nargs="*")
    parser.add_argument("--provider")
    parser.add_argument("--model")
    parser.add_argument("--project", help="project id (labtools.projects): its protocol is the persona")
    parser.add_argument("--protocol", help="protocol file in protocols/ to activate first")
    args = parser.parse_args(argv)

    set_session(new_session())
    if args.project and (error := load_into_session(args.project)):
        sys.exit(error)
    if args.protocol:
        print(activate_protocol(args.protocol))
    model = get_llm_model(args.provider, args.model)
    agent = build_agent(model, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": uuid.uuid4().hex}, "recursion_limit": RECURSION_LIMIT}
    if args.question:
        print(_turn(agent, " ".join(args.question), config))
        return
    print(f"MolAgent on {getattr(model, 'model_name', model)}. Empty line to quit.")
    for line in sys.stdin if not sys.stdin.isatty() else iter(lambda: input("\nyou> "), ""):
        if not line.strip():
            break
        print("\nMolAgent> " + _turn(agent, line.strip(), config))


if __name__ == "__main__":
    main()
