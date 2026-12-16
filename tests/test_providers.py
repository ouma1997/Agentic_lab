"""models.yaml and the provider factory: roles, defaults, parameter precedence, errors, the desk."""

from __future__ import annotations

import json

import pytest

from runtime import providers
from runtime.providers import (MODEL_CONFIGS, Env, desk_patch, get_available_models,
                               get_default_model_for_provider, get_llm_model, load_models,
                               model_from_spec, model_params, register_provider, role_spec)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("DEFAULT_MODEL_PROVIDER", "LOCAL_LLM_BASE_URL", "LOCAL_LLM_API_KEY", "OPENAI_API_KEY",
                 "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    saved = dict(MODEL_CONFIGS)
    yield
    MODEL_CONFIGS.clear()
    MODEL_CONFIGS.update(saved)


def test_the_local_qwen_is_the_default():
    assert providers.default_provider() == "local"
    assert get_default_model_for_provider() == "qwen3.8-27b"
    params = model_params()
    assert params["model"] == "qwen3.8-27b"
    assert params["base_url"] == "http://127.0.0.1:8000/v1"


def test_qwen_is_never_greedy_and_thinking_is_off_by_default():
    params = model_params("local")
    assert params["temperature"] > 0
    assert params["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


def test_a_thinking_variant_sends_the_served_model_id():
    params = model_params("local", "qwen3.8-27b-thinking")
    assert params["model"] == "qwen3.8-27b"
    assert params["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True


def test_parameters_apply_base_then_model_then_arguments():
    params = model_params("local", "qwen3.8-27b", temperature=0.2, max_tokens=99)
    assert params["temperature"] == 0.2 and params["max_tokens"] == 99
    assert params["timeout"] == 600                      # from base_params


def test_env_values_are_read_when_the_model_is_built(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://other-host:9000/v1")
    assert model_params("local")["base_url"] == "http://other-host:9000/v1"


def test_the_default_provider_follows_the_environment(monkeypatch):
    monkeypatch.setenv("DEFAULT_MODEL_PROVIDER", "anthropic")
    assert providers.default_provider() == "anthropic"


def test_get_llm_model_builds_the_configured_class():
    model = get_llm_model("local")
    assert type(model).__name__ == "ChatOpenAI"
    assert model.model_name == "qwen3.8-27b"
    assert str(model.openai_api_base).startswith("http://127.0.0.1:8000")


def test_unknown_provider_and_missing_key_explain_the_fix():
    with pytest.raises(ValueError, match="Unknown model provider"):
        get_llm_model("nope")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        get_llm_model("openai")


def test_available_models_only_lists_providers_that_can_run(monkeypatch):
    assert "local" in get_available_models() and "openai" not in get_available_models()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert "gpt-5.5" in get_available_models()["openai"]


def test_register_provider_adds_an_entry_and_checks_its_shape():
    with pytest.raises(ValueError, match="missing"):
        register_provider("broken", {"class": "x:y"})
    register_provider("lab-vllm", {
        "class": "langchain_openai:ChatOpenAI", "default_model": "m1", "api_key_env": None,
        "base_params": {"base_url": Env("LAB_VLLM_URL", "http://10.0.0.2:8000/v1"), "api_key": "EMPTY"},
        "models": {"m1": {"temperature": 0.5}},
    })
    params = model_params("lab-vllm")
    assert params == {"base_url": "http://10.0.0.2:8000/v1", "api_key": "EMPTY",
                      "temperature": 0.5, "model": "m1"}


def test_model_from_spec_parses_provider_and_model():
    assert model_from_spec(None, default="fallback") == "fallback"
    assert model_from_spec("local:qwen3.8-27b").model_name == "qwen3.8-27b"
    assert model_from_spec("local").model_name == "qwen3.8-27b"


def test_the_gateway_catalog_shape_is_kept():
    """ws_gateway sends provider ids, model lists and default_model to the headset as JSON."""
    catalog = {p: list(c["models"]) or [c["default_model"]] for p, c in MODEL_CONFIGS.items()}
    json.dumps(catalog)
    for config in MODEL_CONFIGS.values():
        assert isinstance(config["default_model"], str)
        assert isinstance(config["models"], dict)
    from molagent.models import MODEL_CONFIGS as facade, get_llm_model as facade_factory
    assert facade is MODEL_CONFIGS and facade_factory is get_llm_model


def test_every_role_names_a_configured_provider_and_model():
    for role in ("agent", "memory", "desk", "vision"):
        provider, _, model = role_spec(role).partition(":")
        assert provider in MODEL_CONFIGS and model in MODEL_CONFIGS[provider]["models"], role


def test_a_key_with_a_default_is_optional_and_a_bare_key_is_required():
    assert MODEL_CONFIGS["local"]["api_key_env"] is None          # ${LOCAL_LLM_API_KEY:-EMPTY}
    assert model_params("local")["api_key"] == "EMPTY"
    assert MODEL_CONFIGS["deepseek"]["api_key_env"] == "DEEPSEEK_API_KEY"


def test_a_models_file_rejects_unknown_provider_types(tmp_path):
    bad = tmp_path / "models.yaml"
    bad.write_text("providers:\n  x: {type: carrier-pigeon, models: {m: {}}}\n")
    with pytest.raises(ValueError, match="carrier-pigeon"):
        load_models(bad)


def test_the_desk_gets_ready_providers_only_and_no_aliases():
    rows = {row["id"]: row["config"] for row in desk_patch()}
    routes = rows["llm-pi-ai"]["providers"]
    assert list(routes) == ["local"]                               # no other keys are set here
    local = routes["local"]
    assert local["api"] == "openai-completions" and local["baseURL"].endswith("/v1")
    assert local["apiKeyEnv"] == "LOCAL_LLM_API_KEY"
    assert providers.desk_env() == {"LOCAL_LLM_API_KEY": "EMPTY"}  # dsh needs the variable to exist
    assert [m["id"] for m in local["models"]] == ["qwen3.8-27b"]   # the thinking alias is MolAgent-only
    assert local["models"][0]["input"] == ["text", "image"]
    assert rows["agent-default-model"] == {"provider": "local", "model": "qwen3.8-27b", "reasoningEffort": "off"}


def test_a_catalog_provider_reaches_the_desk_once_its_key_is_set(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    route = desk_patch()[0]["config"]["providers"]["anthropic"]
    assert route["apiKeyEnv"] == "ANTHROPIC_API_KEY" and "api" not in route   # dsh's catalog fills the rest
    assert {"id": "claude-sonnet-5-5"} in route["models"]
