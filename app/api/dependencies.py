from uuid import UUID

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.core.exceptions import UnauthorizedError
from app.core.security import decode_access_token, get_client_ip, rate_limiter
from app.integrations.beyond_presence import BeyondPresenceAdapter, VideoAdapterProtocol
from app.integrations.gemini_embeddings import EmbeddingClientProtocol, GeminiEmbeddingClient
from app.integrations.groq_client import GroqLLMClient, LLMServiceProtocol
from app.models.user import User

AUTH_COOKIE_NAME = "ai_interviewer_session"


def get_llm_client(settings: Settings = Depends(get_settings)) -> LLMServiceProtocol:
    return GroqLLMClient(settings=settings)


def get_embedding_client(settings: Settings = Depends(get_settings)) -> EmbeddingClientProtocol:
    return GeminiEmbeddingClient(settings=settings)


def get_video_adapter(settings: Settings = Depends(get_settings)) -> VideoAdapterProtocol:
    return BeyondPresenceAdapter(settings=settings)


def enforce_standard_rate_limit(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> None:
    ip = get_client_ip(request)
    rate_limiter.check(f"std:{ip}", limit=settings.rate_limit_per_minute, window_seconds=60)


def enforce_upload_rate_limit(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> None:
    ip = get_client_ip(request)
    rate_limiter.check(f"upload:{ip}", limit=settings.upload_rate_limit_per_minute, window_seconds=60)


def _extract_token(request: Request) -> str | None:
    auth_header = request.headers.get("authorization")
    if auth_header and auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    cookie_token = request.cookies.get(AUTH_COOKIE_NAME)
    return cookie_token.strip() if cookie_token else None


def get_optional_current_user(
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> User | None:
    token = _extract_token(request)
    if not token:
        return None
    user_id_str = decode_access_token(token, settings.auth_secret_key)
    if not user_id_str:
        return None
    try:
        user_uuid = UUID(user_id_str)
    except ValueError:
        return None
    return db.get(User, user_uuid)


def get_current_user(
    user: User | None = Depends(get_optional_current_user),
) -> User:
    if user is None:
        raise UnauthorizedError("Please sign in to continue.")
    return user
