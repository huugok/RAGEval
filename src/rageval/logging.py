"""Structured logging with correlation IDs and no credential leakage."""

from __future__ import annotations

import logging
import sys
from collections.abc import MutableMapping
from contextvars import ContextVar
from typing import Any, TextIO, cast

import structlog

from rageval.config import Settings

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
_configured = False
_SENSITIVE = {"api_key", "authorization", "password", "token", "secret"}


class _DynamicStream:
    """Resolves the target stream at write time (avoids stale captured streams)."""

    def __init__(self, name: str) -> None:
        self.name = name

    def write(self, message: str) -> None:
        stream = sys.stderr if self.name == "stderr" else sys.stdout
        stream.write(message)

    def flush(self) -> None:
        stream = sys.stderr if self.name == "stderr" else sys.stdout
        stream.flush()


def configure_logging(
    settings: Settings, *, force: bool = False, stream_name: str = "stdout"
) -> None:
    global _configured
    if _configured and not force:
        return
    sink = _DynamicStream(stream_name)
    logging.basicConfig(
        format="%(message)s",
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        stream=sink,
        force=force,
    )
    renderer: Any = (
        structlog.processors.JSONRenderer()
        if settings.log_json
        else structlog.dev.ConsoleRenderer()
    )
    structlog.configure(
        logger_factory=structlog.PrintLoggerFactory(file=cast(TextIO, sink)),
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
        cache_logger_on_first_use=False,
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
