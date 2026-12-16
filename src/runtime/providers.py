"""LLM providers, defined in one file: models.yaml at the repository root.

models.yaml assigns a "provider:model" to each role and lists every provider in one shape (type,
endpoint, key variable, models and their parameters). This module turns it into chat models:

    get_llm_model(provider, model)   a LangChain chat model (no arguments: the `agent` role's); its
                                     token use is recorded (runtime.usage)
    model_for(role)                  the chat model models.yaml assigns to a role
    MODEL_CONFIGS                    the provider table, in the shape the AR gateway reads
    desk_patch()                     the desk UI's model routes (run_desk.sh writes them at start)

Parameters apply in order: provider params -> model params -> call arguments. ${NAME} and
${NAME:-default} values are read from the environment when a model is built, not at import.
AGENTIC_LAB_MODELS points at another models file; DEFAULT_MODEL_PROVIDER overrides the agent
role's provider. register_provider() adds a provider at runtime.

MODEL_CONFIGS[provider] keeps the shape the AR gateway sends to the headset: "class",
"default_model" (a plain string), "api_key_env", "base_params" and "models" ({id: params}).
"""

from __future__ import annotations

import argparse
import importlib
import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

import config.settings  # noqa: F401  (loads src/utils/.env, where API keys live)
from utils.session_artifacts import repo_root

# type -> (chat model class, constructor parameter for the key, for the endpoint)
TYPES = {
    "openai_compatible": ("langchain_openai:ChatOpenAI", "api_key", "base_url"),
    "openai": ("langchain_openai:ChatOpenAI", "api_key", "base_url"),
    "anthropic": ("langchain_anthropic:ChatAnthropic", "api_key", "base_url"),
    "google": ("langchain_google_genai:ChatGoogleGenerativeAI", "google_api_key", None),
}
_REQUIRED_KEYS = {"class", "default_model", "api_key_env", "base_params", "models"}
_VAR = re.compile(r"^\$\{(\w+)(?::-(.*))?\}$")


@dataclass(frozen=True)
class Env:
    """An environment variable resolved when a model is built."""

    name: str
    default: Any = None

    def resolve(self) -> Any:
        return os.getenv(self.name, self.default)


def _value(value: Any) -> Any:
    """'${NAME}' / '${NAME:-default}' -> Env; anything else unchanged."""
    match = _VAR.match(value) if isinstance(value, str) else None
    return Env(match.group(1), match.group(2)) if match else value


def _resolve(value: Any) -> Any:
    if isinstance(value, Env):
        return value.resolve()
    if isinstance(value, dict):
        return {k: _resolve(v) for k, v in value.items()}
    return value


def models_file() -> Path:
    return Path(os.getenv("AGENTIC_LAB_MODELS") or repo_root() / "models.yaml")


def load_models(path: Path | None = None) -> dict[str, Any]:
    data = yaml.safe_load((path or models_file()).read_text(encoding="utf-8")) or {}
    for name, spec in (data.get("providers") or {}).items():
        if spec.get("type") not in TYPES:
            raise ValueError(f"models.yaml: provider '{name}' has type {spec.get('type')!r}; "
                             f"choose from {sorted(TYPES)}.")
    return data


def _provider_config(spec: dict[str, Any]) -> dict[str, Any]:
    """One models.yaml provider entry -> a MODEL_CONFIGS entry."""
    model_class, key_param, url_param = TYPES[spec["type"]]
    key = _value(spec.get("api_key"))
    base = {k: _value(v) for k, v in (spec.get("params") or {}).items()}
    if key is not None:
        base[key_param] = key
    if url_param and spec.get("base_url"):
        base[url_param] = _value(spec["base_url"])
    if spec["type"] in ("openai", "openai_compatible"):
        base.setdefault("stream_usage", True)          # token counts also when the agent streams
    models = {}
    for model_id, entry in (spec.get("models") or {}).items():
        entry = entry or {}
        params = dict(entry.get("params") or {})
        if entry.get("served_as"):
            params["model"] = entry["served_as"]
        models[model_id] = params
    required = key.name if isinstance(key, Env) and key.default is None else None
    return {"class": model_class, "default_model": next(iter(models), ""),
            "api_key_env": required, "base_params": base, "models": models}


_MODELS = load_models()
ROLES: dict[str, str] = dict(_MODELS.get("use") or {})
MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    name.lower(): _provider_config(spec) for name, spec in (_MODELS.get("providers") or {}).items()}


def role_spec(role: str = "agent") -> str:
    """The "provider:model" models.yaml assigns to a role (unknown roles use the agent's)."""
    if role == "agent" and os.getenv("DEFAULT_MODEL_PROVIDER"):
        return os.getenv("DEFAULT_MODEL_PROVIDER").lower()
    return ROLES.get(role) or ROLES.get("agent") or "local"


def default_provider() -> str:
    return role_spec("agent").partition(":")[0].lower()


def _pick(provider: str | None, model_name: str | None) -> tuple[str, str | None]:
    """No provider: the agent role's provider and model. A provider alone: its default model."""
    if provider:
        return provider.lower(), model_name
    role_provider, _, role_model = role_spec("agent").partition(":")
    return role_provider.lower(), model_name or role_model or None


def register_provider(name: str, config: dict[str, Any]) -> None:
    """Add or replace a provider entry (same shape as MODEL_CONFIGS values)."""
    missing = _REQUIRED_KEYS - set(config)
    if missing:
        raise ValueError(f"Provider '{name}' is missing {sorted(missing)}.")
    MODEL_CONFIGS[name.lower()] = config


def _config(provider: str | None) -> dict[str, Any]:
    provider = (provider or default_provider()).lower()
    if provider not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model provider '{provider}'. Choose from {sorted(MODEL_CONFIGS)} "
                         f"or add it to {models_file().name}.")
    return MODEL_CONFIGS[provider]


def provider_ready(provider: str) -> bool:
    """Whether the provider's API key (if it needs one) is set."""
    key_env = _config(provider).get("api_key_env")
    return not key_env or bool(os.getenv(key_env))


def get_default_model_for_provider(provider: str | None = None) -> str | None:
    provider, model = _pick(provider, None)
    return model or _resolve(_config(provider)["default_model"])


def get_available_models() -> dict[str, list[str]]:
    """Providers usable in this environment and their listed model ids."""
    return {name: list(cfg["models"]) or [m for m in [_resolve(cfg["default_model"])] if m]
            for name, cfg in MODEL_CONFIGS.items() if provider_ready(name)}


def model_params(provider: str | None = None, model_name: str | None = None,
                 temperature: float | None = None, **kwargs: Any) -> dict[str, Any]:
    """The constructor parameters get_llm_model would use (provider -> model -> arguments)."""
    provider, model_name = _pick(provider, model_name)
    config = _config(provider)
    target = model_name or _resolve(config["default_model"])
    if not target:
        raise ValueError(f"No model given and provider '{provider}' has no default model.")
    params = _resolve(dict(config["base_params"]))
    params.update(_resolve(dict(config["models"].get(target, {}))))
    params.setdefault("model", target)
    if temperature is not None:
        params["temperature"] = temperature
    params.update(kwargs)
    return {k: v for k, v in params.items() if v is not None}


def get_llm_model(provider: str | None = None, model_name: str | None = None,
                  temperature: float | None = None, *, role: str = "agent", **kwargs: Any):
    """Build the chat model for provider / model_name. Raises ValueError with the fix in the message.
    Its token use is recorded under `role` (runtime.usage)."""
    provider, model_name = _pick(provider, model_name)
    config = _config(provider)
    key_env = config.get("api_key_env")
    if key_env and not os.getenv(key_env):
        raise ValueError(f"Provider '{provider}' needs {key_env} to be set (src/utils/.env).")
    module_name, _, class_name = config["class"].partition(":")
    try:
        model_class = getattr(importlib.import_module(module_name), class_name)
    except ImportError as exc:
        package = module_name.replace("_", "-")
        raise ValueError(f"Provider '{provider}' needs the '{package}' package: uv add {package}") from exc
    params = model_params(provider, model_name, temperature, **kwargs)
    from runtime.usage import ledger

    params["callbacks"] = [*(params.get("callbacks") or []), ledger(role, provider, params["model"])]
    return model_class(**params)


def model_from_spec(spec: str | None, default=None, role: str = "agent"):
    """'provider:model' (or 'provider') -> chat model; None -> default."""
    if not spec:
        return default
    provider, _, model_name = spec.partition(":")
    return get_llm_model(provider, model_name or None, role=role)


def model_for(role: str):
    """The chat model models.yaml assigns to a role (agent, memory, vision, ...)."""
    return model_from_spec(role_spec(role), role=role)


# --- the desk UI (DeepSeek Harness llm-pi-ai routes) ---------------------------------------------

def _desk_route(name: str, spec: dict[str, Any]) -> dict[str, Any]:
    """One provider as a dsh route. Catalog routes (openai, anthropic, google, and any marked
    `desk: {catalog: true}`) take model metadata from dsh's built-in catalog; other
    OpenAI-compatible servers are declared in full."""
    extra = dict(spec.get("desk") or {})
    catalog = extra.pop("catalog", spec["type"] != "openai_compatible")
    route: dict[str, Any] = {"displayName": spec.get("label") or name}
    key = _value(spec.get("api_key"))
    if isinstance(key, Env):
        route["apiKeyEnv"] = key.name                  # dsh reads the key from the environment
    base_url = _resolve(_value(spec.get("base_url")))
    if not catalog:
        route.update(api="openai-completions", baseURL=base_url)
    elif base_url:
        route["baseURL"] = base_url
    models = []
    for model_id, entry in (spec.get("models") or {}).items():
        entry = entry or {}
        if entry.get("served_as", model_id) != model_id:
            continue                                   # aliases (e.g. a thinking variant) are MolAgent-only
        model = {"id": model_id}
        if not catalog:
            model.update(name=model_id, contextWindow=int(spec.get("context_window") or 65536),
                         maxTokens=int((entry.get("params") or {}).get("max_tokens") or 16384),
                         input=["text", "image"] if entry.get("vision") else ["text"])
        model.update(entry.get("desk") or {})
        models.append(model)
    route["models"] = models
    route.update(extra)
    return route


def desk_patch() -> list[dict[str, Any]]:
    """dsh patch rows: the model routes of every ready provider and the desk's default model."""
    data = load_models()
    routes = {name: _desk_route(name, spec) for name, spec in data["providers"].items()
              if provider_ready(name)}
    provider, _, model = role_spec("desk").partition(":")
    if provider not in routes:
        raise ValueError(f"The desk model {role_spec('desk')} is not available (is its API key set?).")
    default = {"provider": provider, "model": model or MODEL_CONFIGS[provider]["default_model"]}
    effort = ((data["providers"][provider].get("models") or {}).get(default["model"]) or {}).get("desk_reasoning")
    if effort is not None:
        default["reasoningEffort"] = str(effort)
    return [{"id": "llm-pi-ai", "config": {"providers": routes}},
            {"id": "agent-default-model", "config": default}]


def desk_env() -> dict[str, str]:
    """The key variables of the desk's routes, as dsh must see them in its environment: the value
    loaded from src/utils/.env, or the default of an optional key (e.g. a local server's "EMPTY")."""
    keys = [_value(spec.get("api_key")) for name, spec in load_models()["providers"].items()
            if provider_ready(name)]
    return {k.name: str(os.getenv(k.name) or k.default) for k in keys if isinstance(k, Env)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m runtime.providers",
                                     description="Show the models.yaml roles and providers.")
    parser.add_argument("--desk-patch", metavar="FILE", help="write the desk UI's model routes to FILE")
    args = parser.parse_args(argv)
    if args.desk_patch:
        Path(args.desk_patch).write_text(
            "# Generated from models.yaml by `python -m runtime.providers --desk-patch`. Do not edit.\n"
            + yaml.safe_dump(desk_patch(), sort_keys=False), encoding="utf-8")
        for name, value in desk_env().items():         # run_desk.sh evals these; never written to disk
            print(f"export {name}={shlex.quote(value)}")
        return
    print(f"Models file: {models_file()}\n\nRoles:")
    for role in ROLES:
        print(f"  {role:<10} {role_spec(role)}")
    print("\nProviders:")
    for name, cfg in MODEL_CONFIGS.items():
        state = "ready" if provider_ready(name) else f"needs {cfg['api_key_env']}"
        print(f"  {name:<10} {state:<28} {', '.join(cfg['models'])}")


if __name__ == "__main__":
    main()
