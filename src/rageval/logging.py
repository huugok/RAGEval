"""Structured logging with correlation IDs and no credential leakage."""

from __future__ import annotations

import logging
from collections.abc import MutableMapping
from contextvars import ContextVar
from typing import Any

import structlog

from rageval.config import Settings

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
_configured = False
_SENSITIVE = {"api_key", "authorization", "password", "token", "secret"}


def configure_logging(settings: Settings) -> None:
    global _configured
    if _configured:
        return
    logging.basicConfig(
        format="%(message)s",
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
    )
    renderer: Any = (
        structlog.processors.JSONRenderer()
        if settings.log_json
        else structlog.dev.ConsoleRenderer()
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _redact,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.log_level.upper(), logging.INFO)
        ),
        cache_logger_on_first_use=True,
    )
    _configured = True


def _redact(
    _: Any, __: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    for key in list(event_dict):
        if any(word in key.casefold() for word in _SENSITIVE):
            event_dict[key] = "***"
    return event_dict


def bind_request_id(request_id: str) -> None:
    structlog.contextvars.bind_contextvars(request_id=request_id)
    _request_id.set(request_id)


def clear_request_id() -> None:
    structlog.contextvars.clear_contextvars()
    _request_id.set(None)


def get_request_id() -> str | None:
    return _request_id.get()


def get_logger(name: str) -> Any:
    return structlog.get_logger(name)
