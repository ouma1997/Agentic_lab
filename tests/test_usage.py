"""Token use: the ledger every model built by runtime.providers writes, the desk's logs, the report."""

from __future__ import annotations

import json
import time

import zstandard
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from core.session import new_session, use_session
from runtime import usage
from runtime.providers import get_llm_model


def test_every_model_from_the_factory_records_its_token_use():
    model = get_llm_model("local", role="memory")
    handler = next(c for c in model.callbacks if type(c).__name__ == "UsageLedger")
    reply = AIMessage(content="ok", usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150})
    with use_session(new_session(project="qc-run")):
        handler.on_llm_end(LLMResult(generations=[[ChatGeneration(message=reply)]]))
    row = usage.lab_calls(0)[-1]
    assert (row["role"], row["project"], row["provider"], row["model"]) == ("memory", "qc-run", "local", "qwen3.8-27b")
    assert (row["input"], row["output"]) == (120, 30)


def test_the_desk_logs_count_and_cloud_models_are_priced(tmp_path, monkeypatch):
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "dsh"))
    project = tmp_path / "projects" / "qc-run"
    project.mkdir(parents=True)
    (project / "project.json").write_text("{}")
    rows = [{"type": "session", "id": "session-a", "cwd": str(project)},
            {"type": "assistant/message", "seq": 1, "time": time.time() * 1000,
             "data": {"usage": {"inputTokens": 1_000_000, "outputTokens": 100_000},
                      "message": {"source": {"provider": "anthropic", "model": "claude-sonnet-5-5"}}}}]
    log = tmp_path / "dsh" / "sessions" / "x" / "session-a" / "session.v4.jsonl.zstd"
    log.parent.mkdir(parents=True)
    log.write_bytes(zstandard.ZstdCompressor().compress("\n".join(map(json.dumps, rows)).encode()))
    by_model = {r["model"]: r for r in usage.report(days=1, by="model", project="qc-run")}
    sonnet = by_model["anthropic:claude-sonnet-5-5"]                    # models.yaml: 2 in, 10 out per Mtok
    assert sonnet["calls"] == 1 and sonnet["input"] == 1_000_000 and sonnet["cost"] == 3.0
    assert {r["role"] for r in usage.report(days=1, by="role", project="qc-run")} >= {"desk"}
    assert usage.report(days=1, by="model", project="other") == []
