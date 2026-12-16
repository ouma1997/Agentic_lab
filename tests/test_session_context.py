"""
Tests for core.session -- the session state that works without Streamlit.

Run: pytest tests/test_session_context.py -v
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import subprocess
import sys
import types

import pytest

from core.session import (
    app_session,
    current_store,
    is_streamlit_context,
    new_session,
    reset_session,
    set_session,
    streamlit_state,
    use_session,
)
from core.session_defaults import DEFAULTS, build_defaults


# --- the proxy's interface --- #

def test_attribute_and_item_access_agree():
    with use_session():
        app_session.base_llm = "sentinel"
        assert app_session.base_llm == "sentinel"
        assert app_session["base_llm"] == "sentinel"
        assert app_session.get("base_llm") == "sentinel"
        app_session["base_llm"] = "other"
        assert app_session.base_llm == "other"


def test_missing_key_raises_attribute_error_not_key_error():
    """Call sites do getattr(session, k, default) and hasattr(session, k)."""
    with use_session():
        with pytest.raises(AttributeError):
            app_session.definitely_not_a_key
        assert getattr(app_session, "definitely_not_a_key", "fallback") == "fallback"
        assert not hasattr(app_session, "definitely_not_a_key")
        with pytest.raises(KeyError):
            app_session["definitely_not_a_key"]


def test_get_returns_the_callers_default_for_a_missing_key():
    with use_session({}):
        assert app_session.get("nope") is None
        assert app_session.get("nope", 5) == 5


def test_contains_setdefault_pop_and_delete():
    with use_session({}):
        assert "k" not in app_session
        assert app_session.setdefault("k", []) == []
        assert "k" in app_session
        app_session.setdefault("k", ["ignored"]).append(1)
        assert app_session["k"] == [1]
        assert app_session.pop("k") == [1]
        assert app_session.pop("k", "default") == "default"

        app_session.tmp = 1
        del app_session.tmp
        assert "tmp" not in app_session
        with pytest.raises(AttributeError):
            del app_session.tmp


def test_keys_and_mapping_views():
    with use_session({"a": 1, "b": 2}):
        assert set(app_session.keys()) == {"a", "b"}
        assert dict(app_session.items()) == {"a": 1, "b": 2}
        assert len(app_session) == 2
        assert set(app_session) == {"a", "b"}
        assert app_session.as_dict() == {"a": 1, "b": 2}


def test_no_key_shadows_a_proxy_method():
    """A session key named e.g. "get" would be unreachable by attribute access."""
    methods = {"get", "setdefault", "pop", "keys", "items", "values", "update",
               "clear", "as_dict"}
    assert methods.isdisjoint(DEFAULTS)


def test_repr_does_not_leak_values():
    with use_session({"base_llm": "secret-object"}):
        assert "secret-object" not in repr(app_session)


# --- isolation between sessions --- #

def test_two_scopes_cannot_see_each_others_base_llm():
    """The property the whole module exists for (see G1: base_llm has no graph channel)."""
    a, b = new_session(), new_session()

    with use_session(a):
        app_session.base_llm = "llm-A"
        assert app_session.get("base_llm") == "llm-A"

    with use_session(b):
        assert app_session.get("base_llm") is None, "session B saw session A's LLM"
        app_session.base_llm = "llm-B"

    assert a["base_llm"] == "llm-A"
    assert b["base_llm"] == "llm-B"

    with use_session(a):
        assert app_session.base_llm == "llm-A"


def test_mutable_defaults_are_not_shared_between_sessions():
    a, b = new_session(), new_session()
    assert a["umap_settings"] is not b["umap_settings"]
    with use_session(a):
        app_session.multiscale_analysis_visualizations.append({"path": "x.png"})
    assert b["multiscale_analysis_visualizations"] == []


def test_nesting_restores_the_outer_session():
    outer, inner = new_session(), new_session()
    with use_session(outer):
        app_session.marker = "outer"
        with use_session(inner):
            app_session.marker = "inner"
            assert app_session.marker == "inner"
        assert app_session.marker == "outer"


def test_worker_threads_keep_the_session_when_the_context_is_copied():
    """budget_planning fans materials out through a ThreadPoolExecutor."""
    store = new_session(base_llm="llm-in-thread")

    def read_base_llm():
        return app_session.get("base_llm")

    with use_session(store):
        ctx = contextvars.copy_context()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: ctx.run(read_base_llm), range(4)))

    assert results == ["llm-in-thread"] * 4


def test_set_and_reset_session_without_the_context_manager():
    store = new_session()
    token = set_session(store)
    try:
        app_session.marker = 1
    finally:
        reset_session(token)
    assert store["marker"] == 1
    assert "marker" not in current_store()


# --- Streamlit detection (G2) --- #

def test_no_streamlit_means_no_streamlit_backing():
    """Absence from sys.modules is a sufficient negative: no import, no context."""
    assert "streamlit" not in sys.modules or streamlit_state() is None
    assert not is_streamlit_context()


def test_an_explicit_bind_is_what_app_session_reads():
    """Frontends bind their own mapping; app_session never falls back to a UI framework's state."""
    store = new_session()
    with use_session(store):
        assert app_session.get("base_llm") is None
        app_session.base_llm = "from-connection"
    assert store["base_llm"] == "from-connection"
    assert not is_streamlit_context()


# --- the key schema --- #

def test_build_defaults_is_a_deep_copy():
    d = build_defaults()
    d["umap_settings"]["n_neighbors"] = 999
    d["chat_histories"]["general_chat"].append("x")
    assert DEFAULTS["umap_settings"]["n_neighbors"] == 5
    assert DEFAULTS["chat_histories"]["general_chat"] == []


def test_defaults_cover_the_keys_non_ui_code_reads():
    """Keys that molagent/agents/memory read with a non-None expectation."""
    for key in (
        "base_llm", "provider_selectbox", "model_selectbox", "agent_mode",
        "current_protocol_text", "current_protocol_filename", "umap_settings",
        "uploaded_file_details", "multiscale_analysis_visualizations",
        "general_tabular_plots", "chat_histories",
        "general_chat_context_summary", "loaded_biological_implications",
    ):
        assert key in DEFAULTS, key


def test_model_selectbox_default_is_a_real_model_name():
    """The gateway must not get None where Streamlit gets a model name."""
    assert isinstance(DEFAULTS["model_selectbox"], str)
    assert DEFAULTS["model_selectbox"]


def test_widget_owned_keys_are_not_seeded():
    """Pre-seeding a widget's key hands the widget a value it may not accept."""
    for key in (
        "selected_memory_database", "agent_mode_selector", "file_uploader_chat",
        "protocol_uploader", "observer_stream_url", "rename_error",
        "rename_success", "session_artifacts_dir", "memory_collection_timestamp",
        "loaded_memory_database",
    ):
        assert key not in DEFAULTS, key


