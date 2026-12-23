from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.dependencies import (
    enforce_standard_rate_limit,
    get_embedding_client,
    get_llm_client,
    get_optional_current_user,
)
from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.core.exceptions import ForbiddenError, NotFoundError, UnauthorizedError
from app.core.logging import interview_id_ctx
from app.integrations.gemini_embeddings import EmbeddingClientProtocol
from app.integrations.groq_client import LLMServiceProtocol
from app.models.interview import Interview
from app.models.user import User
from app.schemas.evaluation import ReportResponse
from app.services.rag_service import RAGService
from app.services.report_generator import ReportGeneratorService

router = APIRouter(prefix="/interviews", tags=["reports"])


@router.get(
    "/{interview_id}/report",
    response_model=ReportResponse,
    dependencies=[Depends(enforce_standard_rate_limit)],
)
def get_interview_report(
    interview_id: UUID,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    llm_client: LLMServiceProtocol = Depends(get_llm_client),
    embedding_client: EmbeddingClientProtocol = Depends(get_embedding_client),
    current_user: User | None = Depends(get_optional_current_user),
) -> ReportResponse:
    interview_id_ctx.set(str(interview_id))
    interview = db.get(Interview, interview_id)
    if not interview:
        raise NotFoundError("Interview not found.", error_code="interview_not_found")
    if interview.user_id is not None:
        if current_user is None:
            raise UnauthorizedError("Please sign in to view this interview report.")
        if interview.user_id != current_user.id:
            raise ForbiddenError("You do not have access to this report.")
    rag_service = RAGService(settings=settings, embedding_client=embedding_client)
    service = ReportGeneratorService(llm_client=llm_client, rag_service=rag_service)
    return service.get_or_generate_report(db, interview_id)
