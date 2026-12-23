from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.dependencies import get_embedding_client, get_video_adapter
from app.core.config import Settings, get_settings
from app.core.database import check_database_health, get_db
from app.integrations.beyond_presence import VideoAdapterProtocol
from app.integrations.gemini_embeddings import EmbeddingClientProtocol
from app.schemas.common import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    video_adapter: VideoAdapterProtocol = Depends(get_video_adapter),
    embedding_client: EmbeddingClientProtocol = Depends(get_embedding_client),
) -> HealthResponse:
    db_ok = "ok"
    try:
        check_database_health(db)
    except Exception:
        db_ok = "error"
    return HealthResponse(
        status="ok" if db_ok == "ok" else "degraded",
        database=db_ok,
        groq_configured=bool(settings.groq_api_key),
        beyond_presence_configured=video_adapter.is_configured,
        rag_configured=embedding_client.is_configured,
    )
