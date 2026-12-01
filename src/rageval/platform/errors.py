"""Stable, machine-readable platform errors."""


class PlatformException(Exception):
    """Base exception with a code and a suggested recovery action."""

    code = "platform_error"
    status_code = 400

    def __init__(self, message: str, suggestion: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.suggestion = suggestion

    def as_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "message": self.message,
            "suggestion": self.suggestion,
            "status_code": self.status_code,
        }


class NotFoundError(PlatformException):
    code = "not_found"
    status_code = 404


class ValidationError(PlatformException):
    code = "validation_error"
    status_code = 422


class AdapterError(PlatformException):
    code = "adapter_error"
    status_code = 502


class ExperimentError(PlatformException):
    code = "experiment_error"
    status_code = 500
