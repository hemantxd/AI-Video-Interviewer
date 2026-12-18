from typing import Any


class AppError(Exception):
    """Base application exception mapped to a structured API error response."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if error_code is not None:
            self.error_code = error_code
        if status_code is not None:
            self.status_code = status_code
        self.details = details or {}


class NotFoundError(AppError):
    status_code = 404
    error_code = "not_found"


class ValidationAppError(AppError):
    status_code = 422
    error_code = "validation_error"


class InvalidFileTypeError(AppError):
    status_code = 415
    error_code = "invalid_file_type"


class FileTooLargeError(AppError):
    status_code = 413
    error_code = "file_too_large"


class UnreadableResumeError(AppError):
    status_code = 422
    error_code = "unreadable_pdf"


class InvalidStateTransitionError(AppError):
    status_code = 409
    error_code = "invalid_state_transition"


class ConflictAppError(AppError):
    status_code = 409
    error_code = "conflict"


class UnauthorizedError(AppError):
    status_code = 401
    error_code = "unauthorized"


class ForbiddenError(AppError):
    status_code = 403
    error_code = "forbidden"


class RateLimitError(AppError):
    status_code = 429
    error_code = "rate_limit_exceeded"


class LLMProviderError(AppError):
    status_code = 502
    error_code = "llm_provider_error"


class LLMTimeoutError(AppError):
    status_code = 504
    error_code = "llm_timeout"


class LLMRateLimitError(AppError):
    status_code = 429
    error_code = "llm_rate_limit"


class VideoProviderError(AppError):
    status_code = 502
    error_code = "video_provider_error"


class ConfigurationAppError(AppError):
    status_code = 503
    error_code = "service_not_configured"
