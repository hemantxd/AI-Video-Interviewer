from typing import Any

from pydantic import BaseModel


class ErrorResponse(BaseModel):
    error_code: str
    message: str
    details: dict[str, Any] = {}
    request_id: str | None = None


class HealthResponse(BaseModel):
    status: str
    database: str
    groq_configured: bool
    beyond_presence_configured: bool
    rag_configured: bool = False
