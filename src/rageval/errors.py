"""Typed error hierarchy and exit codes for the RAGEval CLI and Python API."""

from __future__ import annotations

from typing import Any

EXIT_SUCCESS = 0
EXIT_VALIDATION = 2
EXIT_RUNTIME = 3
EXIT_NOT_FOUND = 4


class RAGEvalError(Exception):
    """Base error with machine-readable code, suggestion, and exit code."""

    code: str = "runtime_error"
    exit_code: int = EXIT_RUNTIME

    def __init__(self, message: str, suggestion: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.suggestion = suggestion

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.suggestion:
            payload["suggestion"] = self.suggestion
        return payload


class ValidationError(RAGEvalError):
    code = "validation_error"
    exit_code = EXIT_VALIDATION


class NotFoundError(RAGEvalError):
    code = "not_found"
    exit_code = EXIT_NOT_FOUND


class RuntimeToolError(RAGEvalError):
    code = "runtime_error"
    exit_code = EXIT_RUNTIME
