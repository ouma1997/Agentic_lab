"""The live bench state from the AR vision agent (ObserverVision), for the chat agent.

The gateway keeps a short summary in the session (`observer_live_context`) that is added to every
chat prompt; this tool is the on-demand detailed read, used for questions such as
"did I skip step 4?".
"""

from __future__ import annotations

import json

from core.session import app_session

MAX_FRAMES = 12


def get_observer_vision_state() -> str:
    """Read the live AR session: current protocol step, which steps are done, and the recent
    frame-by-frame observations of the bench. Use it for questions about what actually happened
    ("did I skip step 4?", "what did you see me do?"). Returns an error when no AR session runs."""
    agent = app_session.get("observer_ws_agent")
    if agent is None:
        return ("Error: no live AR vision session is connected, so there is no bench state to read. "
                "Answer from the protocol text instead.")
    try:
        state = agent.get_session_state()
    except Exception as exc:
        return f"Error: could not read the vision session state. {exc}"
    history = state.get("frame_history") or {}
    frames = history.get("frames") or []
    compact = {     # protocol_text is left out: the chat already has the active protocol
        "current_step": state.get("current_step"),
        "total_steps": state.get("total_steps"),
        "protocol_steps": state.get("protocol_steps") or [],
        "key_frame_mode": state.get("key_frame_mode"),
        "session_metadata": state.get("session_metadata") or {},
        "recent_frames": frames[-MAX_FRAMES:],
        "frames_omitted": max(0, len(frames) - MAX_FRAMES),
    }
    for key in ("key_frames", "deviations", "adaptations", "action_types"):
        value = history.get(key)
        if value:
            compact[key] = value[-MAX_FRAMES:] if isinstance(value, list) else value
    return json.dumps(compact, default=str)
