from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import AppError, NotFoundError
from app.core.logging import get_logger
from app.core.security import generate_storage_key, resolve_safe_upload_path, validate_pdf_upload
from app.integrations.groq_client import LLMServiceProtocol
from app.models.candidate import Candidate
from app.models.resume import Resume
from app.schemas.resume import StructuredResumeProfile
from app.services.rag_service import RAGService
from app.services.resume_parser import extract_text_from_pdf

logger = get_logger(__name__)


class ResumeService:
    """Handles PDF validation, storage, text extraction, and Groq structured analysis."""

    def __init__(
        self,
        settings: Settings,
        llm_client: LLMServiceProtocol,
        rag_service: RAGService | None = None,
    ) -> None:
        self.settings = settings
        self.llm_client = llm_client
        self.rag_service = rag_service

    def upload_and_process(
        self,
        db: Session,
        *,
        candidate: Candidate,
        filename: str | None,
        content_type: str | None,
        content: bytes,
    ) -> Resume:
        validate_pdf_upload(
            filename=filename,
            content_type=content_type,
            content=content,
            max_size_bytes=self.settings.max_upload_size_bytes,
        )

        # Extract text before persisting so unreadable/image-only PDFs do not create broken records
        extracted_text = extract_text_from_pdf(
            content,
            min_chars=self.settings.min_resume_text_chars,
            max_chars=self.settings.max_resume_text_chars,
        )

        storage_key = generate_storage_key(".pdf")
        file_path = resolve_safe_upload_path(self.settings.upload_path, storage_key)
        file_path.write_bytes(content)

        resume = Resume(
            candidate_id=candidate.id,
            original_filename=(filename or "resume.pdf")[:255],
            storage_key=storage_key,
            extracted_text=extracted_text,
            processing_status="extracted",
        )
        db.add(resume)
        db.commit()
        db.refresh(resume)

        try:
            profile: StructuredResumeProfile = self.llm_client.analyze_resume(
                candidate_name=candidate.name,
                target_role=candidate.target_role,
                resume_text=extracted_text,
            )
            resume.structured_profile = profile.model_dump()
            resume.processing_status = "analyzed"
            resume.error_message = None
            db.commit()
            db.refresh(resume)
            if self.rag_service and self.rag_service.is_enabled:
                self.rag_service.index_document(
                    db,
                    source_type="resume",
                    text=extracted_text,
                    title=resume.original_filename,
                    user_id=candidate.user_id,
                    resume_id=resume.id,
                    role_tag=candidate.target_role,
                )
            logger.info(
                "Resume analyzed",
                extra={"extra_fields": {"resume_id": str(resume.id), "candidate_id": str(candidate.id)}},
            )
            return resume
        except AppError as exc:
            resume.processing_status = "failed"
            resume.error_message = exc.message[:500]
            db.commit()
            raise

    def get_resume(self, db: Session, resume_id: object) -> Resume:
        resume = db.get(Resume, resume_id)
        if not resume or resume.deleted_at is not None:
            raise NotFoundError("Resume not found.", error_code="resume_not_found")
        return resume
