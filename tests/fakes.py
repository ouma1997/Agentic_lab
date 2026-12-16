"""A scripted chat model for agent tests: replies in order and records every request."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedChatModel(BaseChatModel):
    """Returns the scripted replies in order (the last one repeats); keeps the prompts it got."""

    replies: list[AIMessage]
    prompts: list[list[Any]] = []
    model_name: str = "scripted"
    delay: float = 0.0                       # seconds spent inside each call (worker-thread tests)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.prompts.append(list(messages))
        if self.delay:
            time.sleep(self.delay)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return ChatResult(generations=[ChatGeneration(message=reply.model_copy())])


def call(name: str, args: dict | None = None, call_id: str | None = None) -> AIMessage:
    """An assistant message that calls one tool."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args or {},
                                              "id": call_id or f"call_{name}", "type": "tool_call"}])


def answer(text: str) -> AIMessage:
    return AIMessage(content=text)
