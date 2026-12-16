"""Small framework-neutral logger used by agents and services."""

from __future__ import annotations

import logging
from typing import Optional


class MolLog:
    @staticmethod
    def _message(component: str, msg: Optional[str]) -> tuple[str, str]:
        return (component, msg) if msg is not None else ("General", component)

    @classmethod
    def debug(cls, component: str, msg: Optional[str] = None):
        component, msg = cls._message(component, msg)
        logging.getLogger(component).debug(msg)

    @classmethod
    def info(cls, component: str, msg: Optional[str] = None):
        component, msg = cls._message(component, msg)
        logging.getLogger(component).info(msg)

    @classmethod
    def error(cls, component: str, msg: Optional[str] = None):
        component, msg = cls._message(component, msg)
        logging.getLogger(component).error(msg)

    @classmethod
    def warning(cls, component: str, msg: Optional[str] = None):
        component, msg = cls._message(component, msg)
        logging.getLogger(component).warning(msg)

    @classmethod
    def status(cls, msg: str):
        cls.info("Status", msg)

    @classmethod
    def success(cls, msg: str):
        cls.info("Success", msg)
