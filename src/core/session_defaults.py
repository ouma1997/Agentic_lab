"""
The session key schema: every key a session may hold, with its starting value.

This is the single source of truth for session initialisation. Two consumers:

* ``ui/state_manager.initialize_session_state()`` seeds a Streamlit session from it;
* ``core.session.new_session()`` seeds a per-connection store for the WebSocket
  gateway, which has no Streamlit session state to fall back on.

Having one list is the point -- before this module the Streamlit path declared 45
keys in ``state_manager.py`` while another ~15 were created on the fly deeper in
the UI, so anything reading them outside Streamlit got silent ``None``s.

Seeding rule
------------
A key is listed here only when pre-creating it cannot change behaviour: every
read of it is either ``.get(key, d)`` with ``d`` equal to the value below, or an
``is None`` / truthiness check. Keys that fail that test are deliberately absent,
and each exclusion is noted at the bottom of this file -- pre-seeding them *would*
change what the app does.
"""

from __future__ import annotations

import copy
from typing import Any

from config.settings import DEFAULT_TITLE, DEFAULT_DESCRIPTION
from molagent.models import default_provider, get_default_model_for_provider

__all__ = [
    "DEFAULTS",
    "build_defaults",
    "DEFAULT_CONTEXT_SUMMARY",
    "EMBEDDING_MODEL_OPTIONS",
    "DEFAULT_UMAP_SETTINGS",
]

# --- values shared with the UI --- #

DEFAULT_CONTEXT_SUMMARY = "No specific image context."

EMBEDDING_MODEL_OPTIONS = ["siglip", "siglip2", "clip", "dinov2_dinotxt"]

DEFAULT_UMAP_SETTINGS = {
    "n_comps": 50,
    "n_neighbors": 5,
    "n_pcs": 50,
    "min_dist": 0.3,
    "spread": 1.0,
    "random_state": 0,
    "svd_solver": "arpack",
}

DEFAULT_MODEL_PROVIDER = default_provider()                 # models.yaml: use.agent
_DEFAULT_MODEL = get_default_model_for_provider()


DEFAULTS: dict[str, Any] = {
    # --- UI input state ---
    "chat_title_input": "",
    "chat_description_input": "",
    # --- page configuration ---
    "current_page_title": DEFAULT_TITLE,
    "current_page_description": DEFAULT_DESCRIPTION,
    # --- model selection ---
    "provider_selectbox": DEFAULT_MODEL_PROVIDER,
    "model_selectbox": _DEFAULT_MODEL,
    "previous_provider": DEFAULT_MODEL_PROVIDER,
    "previous_model": _DEFAULT_MODEL,
    # --- embedding model ---
    "embedding_model_selectbox": EMBEDDING_MODEL_OPTIONS[0],
    "previous_embedding_model": EMBEDDING_MODEL_OPTIONS[0],
    # --- UMAP settings ---
    "umap_settings": DEFAULT_UMAP_SETTINGS,
    "previous_umap_settings": DEFAULT_UMAP_SETTINGS,
    # --- protocol ---
    "selected_protocol_file": None,
    "current_protocol_text": None,
    "current_protocol_filename": None,
    # --- chat and analysis ---
    "chat_histories": {"general_chat": []},
    "chat_analysis_df": None,
    "general_chat_context_summary": DEFAULT_CONTEXT_SUMMARY,
    "last_chat_download_filename": None,
    "messages": [],
    # --- file uploads ---
    "uploaded_file_details": {},
    "context_directory": None,
    "context_file_paths": [],
    "parsed_pdf_content": "",
    "temp_dir": None,
    # --- agent / LLM ---
    "agent_graph": None,
    "agent_graph_signature": None,
    "model_signature": None,
    "base_llm": None,
    # --- UI processing ---
    "processing_last_message": False,
    # --- memory database ---
    "loaded_biological_implications": [],
    "memory_database_identifier": None,
    # --- agent mode ---
    "agent_mode": "MolAgent",
    "cellpose_sam_agent": None,
    "cellpose_sam_chat_history": [],
    # --- SingleObjectVision ---
    "single_object_vision_agent": None,
    "single_object_vision_graph_signature": None,
    "single_object_vision_chat_history": [],
    "single_object_vision_analysis_results": {},
    "single_object_vision_visualizations": [],
    "single_object_vision_pipeline_progress": {},
    "single_object_vision_output": {},
    "transferred_single_object_vision_results": {},
    # --- ObserverVision (Streamlit mode) ---
    "observer_vision_agent": None,
    "observer_vision_chat_history": [],
    "observer_current_step": 1,
    "observer_embedding_model": "clip",
    "observer_analysis_interval": 30,
    "observer_latest_guidance": None,
    "observer_latest_frame": None,
    "observer_ip_camera_url": "",
    "capture_snapshot": False,
    "captured_snapshot": None,
    # ObserverVision runtime keys, previously created ad hoc in ui_components.py
    "observer_agent": None,
    "observer_analysis_gen": None,
    "observer_results": [],
    "observer_chat_history": [],
    "observer_is_running": False,
    "observer_last_capture": 0,
    "observer_last_analysis": "",
    "observer_duplicate_count": 0,
    "observer_frame_count": 0,
    "observer_camera_url": "",
    "observer_audio_running": False,
    "observer_audio_active": False,
    "observer_audio_listener": None,
    "observer_transcriptions": [],
    # --- analysis output ---
    "multiscale_analysis_visualizations": [],
    "general_tabular_plots": [],
    "simple_tabular_plots": [],
    "analysis_artifacts": [],
}

# Deliberately NOT seeded -- pre-creating these would change behaviour:
#
#   observer_stream_url         read as .get(key, camera_url); the fallback is
#                               computed, so a seeded value would win over it
#   session_artifacts_dir       created by register_active_collection_timestamp()
#   memory_collection_timestamp and deleted by clear_active_collection_timestamp();
#                               readers pass "" as the default, not None
#   loaded_memory_database      one reader defaults to "" and another to None, so
#                               there is no single seed value that is a no-op
#   rename_error, rename_success
#                               surfaced with `if key in <session>` -- a seeded
#                               key would show a stale message every render
#   widget keys                 agent_mode_selector,
#                               protocol_uploader,
#                               voice_input_ObserverVision -- owned by the widgets
#   selected_memory_database    also a widget key (a selectbox at
#                               ui_components.py:2339); seeding None would hand the
#                               widget a value that is not one of its options
#   UI-transient flags          _agent_mode_changed, waiting_for_session_name,
#                               previous_protocol_filename,
#                               single_object_vision_last_processed_index/_message


def build_defaults() -> dict[str, Any]:
    """A fresh copy of :data:`DEFAULTS`, deep enough that sessions never alias."""
    return copy.deepcopy(DEFAULTS)
