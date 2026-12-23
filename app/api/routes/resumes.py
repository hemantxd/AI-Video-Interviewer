from uuid import UUID

from fastapi import APIRouter, Depends, File, UploadFile, status
from sqlalchemy.orm import Session

from app.api.dependencies import (
    enforce_upload_rate_limit,
    get_embedding_client,
    get_llm_client,
    get_optional_current_user,
)
from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.core.exceptions import ForbiddenError, NotFoundError, UnauthorizedError
from app.integrations.gemini_embeddings import EmbeddingClientProtocol
from app.integrations.groq_client import LLMServiceProtocol
from app.models.candidate import Candidate
from app.models.user import User
from app.schemas.resume import (
    ResumeProfileResponse,
    ResumeStatusResponse,
    ResumeUploadResponse,
    StructuredResumeProfile,
)
from app.services.rag_service import RAGService
from app.services.resume_analyzer import ResumeService

router = APIRouter(tags=["resumes"])


@router.post(
    "/candidates/{candidate_id}/resume",
    response_model=ResumeUploadResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_upload_rate_limit)],
)
async def upload_resume(
    candidate_id: UUID,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    llm_client: LLMServiceProtocol = Depends(get_llm_client),
    embedding_client: EmbeddingClientProtocol = Depends(get_embedding_client),
    current_user: User | None = Depends(get_optional_current_user),
) -> ResumeUploadResponse:
    candidate = db.get(Candidate, candidate_id)
    if not candidate:
        raise NotFoundError("Candidate not found.", error_code="candidate_not_found")
    if candidate.user_id is not None:
        if current_user is None:
            raise UnauthorizedError("Please sign in to upload a resume for this candidate.")
        if candidate.user_id != current_user.id:
            raise ForbiddenError("You do not have access to this candidate.")

    content = await file.read()
    rag_service = RAGService(settings=settings, embedding_client=embedding_client)
    service = ResumeService(settings=settings, llm_client=llm_client, rag_service=rag_service)
    resume = service.upload_and_process(
        db,
        candidate=candidate,
        filename=file.filename,
        content_type=file.content_type,
        content=content,
    )
    profile = (
        StructuredResumeProfile.model_validate(resume.structured_profile)
        if resume.structured_profile
        else None
    )
    return ResumeUploadResponse(
        resume_id=resume.id,
        candidate_id=resume.candidate_id,
        original_filename=resume.original_filename,
        processing_status=resume.processing_status,
        structured_profile=profile,
        created_at=resume.created_at,
    )


@router.get("/resumes/{resume_id}/status", response_model=ResumeStatusResponse)
def get_resume_status(
    resume_id: UUID,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    llm_client: LLMServiceProtocol = Depends(get_llm_client),
) -> ResumeStatusResponse:
    service = ResumeService(settings=settings, llm_client=llm_client)
    resume = service.get_resume(db, resume_id)
    return ResumeStatusResponse(
        resume_id=resume.id,
        candidate_id=resume.candidate_id,
        processing_status=resume.processing_status,
        error_message=resume.error_message,
    )


@router.get("/resumes/{resume_id}", response_model=ResumeProfileResponse)
def get_resume_profile(
    resume_id: UUID,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    llm_client: LLMServiceProtocol = Depends(get_llm_client),
) -> ResumeProfileResponse:
    service = ResumeService(settings=settings, llm_client=llm_client)
    resume = service.get_resume(db, resume_id)
    profile = (
        StructuredResumeProfile.model_validate(resume.structured_profile)
        if resume.structured_profile
        else None
    )
    return ResumeProfileResponse(
        resume_id=resume.id,
        candidate_id=resume.candidate_id,
        original_filename=resume.original_filename,
        processing_status=resume.processing_status,
        structured_profile=profile,
        created_at=resume.created_at,
    )
