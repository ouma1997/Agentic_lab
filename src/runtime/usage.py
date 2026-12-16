"""Token use: what every model call cost, from three records.

    the lab's ledger   every chat model runtime.providers builds carries a callback that appends
                       {time, role, project, provider, model, input, output} to
                       output/usage/usage.jsonl: MolAgent and its subagents (terminal, AR chat),
                       memory work, the vision model in skill scripts
    the desk           DeepSeek Harness records each reply's usage in its session logs
    the model server   the local vLLM server's own totals since it started, for every client
                       (including the AR vision loop, which picks its model outside models.yaml)

report() totals the first two by model, role, project or day, with an estimated cost from the
prices in models.yaml (USD per million tokens; a model without a price costs nothing).

    python -m labtools usage [--days 7] [--by model|role|project|day] [--project ID] [--json]
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from utils.desk_logs import project_of, session_logs
from utils.session_artifacts import data_root

_lock = threading.Lock()


def ledger_path() -> Path:
    return data_root() / "output" / "usage" / "usage.jsonl"


def _record(row: dict[str, Any]) -> None:
    path = ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def ledger(role: str, provider: str, model: str):
    """A LangChain callback that records the token use of each call (attached by runtime.providers)."""
    from langchain_core.callbacks import BaseCallbackHandler

    class UsageLedger(BaseCallbackHandler):
        def on_llm_end(self, response, **kwargs) -> None:
            try:
                usage = {}
                for generations in response.generations:
                    for generation in generations:
                        usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or usage
                if not usage:                           # providers that report it only in llm_output
                    raw = (response.llm_output or {}).get("token_usage") or {}
                    usage = {"input_tokens": raw.get("prompt_tokens", 0), "output_tokens": raw.get("completion_tokens", 0)}
                from core.session import app_session

                _record({"time": time.time(), "source": "lab", "role": role, "project": app_session.get("project") or "",
                         "provider": provider, "model": model, "input": int(usage.get("input_tokens") or 0),
                         "output": int(usage.get("output_tokens") or 0)})
            except Exception:
                pass                                    # accounting never breaks a model call

    return UsageLedger()


def lab_calls(since: float) -> list[dict]:
    path = ledger_path()
    if not path.is_file():
        return []
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return [row for row in rows if row.get("time", 0) >= since]


def desk_calls(since: float) -> list[dict]:
    """One row per desk reply, from the desk's session logs."""
    calls = []
    for _, rows in session_logs():
        project = project_of(rows[0].get("cwd", "."))
        for row in rows:
            data = row.get("data") or {}
            usage, source = data.get("usage"), ((data.get("message") or {}).get("source") or {})
            if row.get("type") != "assistant/message" or not usage or row.get("time", 0) / 1000 < since:
                continue
            calls.append({"time": row["time"] / 1000, "source": "desk", "role": "desk",
                          "project": project.name if project else "", "provider": source.get("provider", "?"),
                          "model": source.get("model", "?"), "input": int(usage.get("inputTokens") or 0),
                          "output": int(usage.get("outputTokens") or 0)})
    return calls


def server_totals() -> dict[str, int] | None:
    """Prompt and generated tokens the local model server counted since it started (Prometheus /metrics)."""
    import requests

    from runtime.providers import model_params

    try:
        base = model_params("local")["base_url"].rstrip("/").removesuffix("/v1")
        text = requests.get(f"{base}/metrics", timeout=3).text
    except Exception:
        return None
    totals = {"prompt": 0, "generated": 0}
    for line in text.splitlines():
        for key, metric in (("prompt", "vllm:prompt_tokens_total"), ("generated", "vllm:generation_tokens_total")):
            if line.startswith(metric):
                totals[key] += int(float(line.rsplit(" ", 1)[1]))
    return totals


def prices() -> dict[tuple[str, str], tuple[float, float]]:
    """(provider, model) -> (USD per million input tokens, per million output tokens), from models.yaml."""
    from runtime.providers import load_models

    table = {}
    for provider, spec in (load_models().get("providers") or {}).items():
        for model, entry in (spec.get("models") or {}).items():
            price = (entry or {}).get("price") or {}
            table[(provider, model)] = (float(price.get("input", 0)), float(price.get("output", 0)))
    return table


def report(days: float = 7, by: str = "model", project: str = "") -> list[dict]:
    """Totals per group (calls, input, output, cost) over the last `days`, the lab's calls and the desk's."""
    since = (datetime.now() - timedelta(days=days)).timestamp()
    calls = [c for c in lab_calls(since) + desk_calls(since) if not project or c["project"] == project]
    table, groups = prices(), defaultdict(lambda: {"calls": 0, "input": 0, "output": 0, "cost": 0.0})
    for c in calls:
        key = {"model": f"{c['provider']}:{c['model']}", "role": c["role"], "project": c["project"] or "(none)",
               "day": datetime.fromtimestamp(c["time"]).strftime("%Y-%m-%d")}[by]
        p_in, p_out = table.get((c["provider"], c["model"]), (0.0, 0.0))
        group = groups[key]
        group["calls"] += 1
        group["input"] += c["input"]
        group["output"] += c["output"]
        group["cost"] += (c["input"] * p_in + c["output"] * p_out) / 1e6
    return [{by: key, **values, "cost": round(values["cost"], 4)} for key, values in sorted(groups.items())]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m labtools usage", description="Token use and its cost.")
    parser.add_argument("--days", type=float, default=7)
    parser.add_argument("--by", choices=["model", "role", "project", "day"], default="model")
    parser.add_argument("--project", default="", help="only this project")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    rows = report(args.days, args.by, args.project)
    server = server_totals()
    if args.json:
        print(json.dumps({"days": args.days, "by": args.by, "rows": rows, "server": server}))
        return
    print(f"Token use, last {args.days:g} days{' in ' + args.project if args.project else ''} (lab calls + desk):")
    print(f"  {args.by:<36} {'calls':>6} {'input':>12} {'output':>10} {'cost USD':>9}")
    for r in rows:
        print(f"  {str(r[args.by])[:36]:<36} {r['calls']:>6} {r['input']:>12,} {r['output']:>10,} {r['cost']:>9.4f}")
    total = {k: sum(r[k] for r in rows) for k in ("calls", "input", "output", "cost")}
    print(f"  {'total':<36} {total['calls']:>6} {total['input']:>12,} {total['output']:>10,} {total['cost']:>9.4f}")
    if server:
        print(f"Local model server since it started (all clients, incl. AR): {server['prompt']:,} prompt, "
              f"{server['generated']:,} generated tokens.")
