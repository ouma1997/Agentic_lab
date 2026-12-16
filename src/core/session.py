"""Framework-neutral, session-scoped application state.

Non-UI code reads and writes :data:`app_session`. Frontends explicitly bind a
mapping with :func:`use_session`; bare scripts use a process-local fallback.
This module never imports or detects a UI framework.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import Any, Iterator, MutableMapping, Optional

__all__ = [
    "app_session",
    "current_store",
    "has_bound_session",
    "is_streamlit_context",
    "new_session",
    "reset_session",
    "set_session",
    "streamlit_state",
    "use_session",
]

_BOUND: contextvars.ContextVar[Optional[MutableMapping[str, Any]]] = contextvars.ContextVar(
    "molagent_session_store", default=None
)
_PROCESS_FALLBACK: dict[str, Any] = {}
_MISSING = object()


def streamlit_state() -> None:
    """Compatibility shim: UI state is never resolved implicitly."""
    return None


def is_streamlit_context() -> bool:
    """Compatibility shim retained for callers migrating to explicit binding."""
    return False


def has_bound_session() -> bool:
    return _BOUND.get() is not None


def current_store() -> MutableMapping[str, Any]:
    bound = _BOUND.get()
    return bound if bound is not None else _PROCESS_FALLBACK


def new_session(**overrides: Any) -> dict[str, Any]:
    from core.session_defaults import build_defaults

    store = build_defaults()
    store.update(overrides)
    return store


def set_session(store: MutableMapping[str, Any]) -> contextvars.Token:
    return _BOUND.set(store)


def reset_session(token: contextvars.Token) -> None:
    _BOUND.reset(token)


@contextlib.contextmanager
def use_session(
    store: Optional[MutableMapping[str, Any]] = None,
) -> Iterator[MutableMapping[str, Any]]:
    store = store if store is not None else new_session()
    token = set_session(store)
    try:
        yield store
    finally:
        reset_session(token)


class _SessionProxy:
    """Mapping/attribute access to the active session store."""

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        value = current_store().get(name, _MISSING)
        if value is _MISSING:
            raise AttributeError(f"session has no key {name!r}")
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        current_store()[name] = value

    def __delattr__(self, name: str) -> None:
        try:
            del current_store()[name]
        except KeyError:
            raise AttributeError(f"session has no key {name!r}") from None

    def __getitem__(self, key: str) -> Any:
        return current_store()[key]

    def __setitem__(self, key: str, value: Any) -> None:
        current_store()[key] = value

    def __delitem__(self, key: str) -> None:
        del current_store()[key]

    def __contains__(self, key: object) -> bool:
        return key in current_store()

    def __iter__(self) -> Iterator[str]:
        return iter(current_store())

    def __len__(self) -> int:
        return len(current_store())

    def __repr__(self) -> str:
        backing = "bound" if has_bound_session() else "process-fallback"
        return f"<session backing={backing} keys={len(current_store())}>"

    def get(self, key: str, default: Any = None) -> Any:
        return current_store().get(key, default)

    def setdefault(self, key: str, default: Any = None) -> Any:
        return current_store().setdefault(key, default)

    def pop(self, key: str, *default: Any) -> Any:
        return current_store().pop(key, *default)

    def keys(self):
        return current_store().keys()

    def items(self):
        return current_store().items()

    def values(self):
        return current_store().values()

    def update(self, *args: Any, **kwargs: Any) -> None:
        current_store().update(*args, **kwargs)

    def clear(self) -> None:
        current_store().clear()

    def as_dict(self) -> dict[str, Any]:
        return dict(current_store())


app_session = _SessionProxy()
