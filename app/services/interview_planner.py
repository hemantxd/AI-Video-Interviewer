from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from app.core.exceptions import AppError, NotFoundError, ValidationAppError
from app.core.logging import get_logger
from app.integrations.groq_client import LLMServiceProtocol
from app.models.candidate import Candidate
from app.models.interview import Interview
from app.models.question import Question
from app.models.resume import Resume

logger = get_logger(__name__)

VALID_TRANSITIONS: dict[str, set[str]] = {
    "draft": {"processing"},
    "processing": {"ready", "failed"},
    "ready": {"in_progress", "abandoned"},
    "in_progress": {"evaluating", "abandoned"},
    "evaluating": {"completed", "failed"},
    "failed": {"processing", "evaluating"},
    "completed": set(),
    "abandoned": set(),
}


def can_transition(current_status: str, next_status: str) -> bool:
    return next_status in VALID_TRANSITIONS.get(current_status, set())


class InterviewPlannerService:
    """Creates interview sessions and generates resume- and role-aware question plans."""

    def __init__(self, llm_client: LLMServiceProtocol) -> None:
        self.llm_client = llm_client

    def create_and_plan(
        self,
        db: Session,
        *,
        candidate_id: UUID,
        resume_id: UUID,
        mode: str,
        question_count: int,
        rubric_weights: dict[str, float] | None = None,
    ) -> Interview:
        candidate = db.get(Candidate, candidate_id)
        if not candidate:
            raise NotFoundError("Candidate not found.", error_code="candidate_not_found")

        resume = db.get(Resume, resume_id)
        if not resume or resume.deleted_at is not None:
            raise NotFoundError("Resume not found.", error_code="resume_not_found")
        if resume.candidate_id != candidate.id:
            raise ValidationAppError(
                "Resume does not belong to the specified candidate.",
                error_code="resume_candidate_mismatch",
            )
        if resume.processing_status != "analyzed" or not resume.structured_profile:
            raise ValidationAppError(
                "Resume must be successfully analyzed before creating an interview.",
                error_code="resume_not_ready",
            )

        interview = Interview(
            candidate_id=candidate.id,
            resume_id=resume.id,
            mode=mode,
            status="draft",
            current_question_index=0,
            conversation_history=[],
            rubric_weights=rubric_weights,
        )
        db.add(interview)
        db.commit()
        db.refresh(interview)

        interview.status = "processing"
        db.commit()

        try:
            plan = self.llm_client.generate_interview_plan(
                candidate_name=candidate.name,
                target_role=candidate.target_role,
                structured_profile=resume.structured_profile,
                question_count=question_count,
            )
            planned_questions = self._deduplicate_questions(plan.questions, question_count)
            if not planned_questions:
                raise ValidationAppError(
                    "Generated interview plan contained no valid questions.",
                    error_code="empty_interview_plan",
                )

            plan_dict: dict[str, Any] = {
                "role_focus_summary": plan.role_focus_summary,
                "question_count": len(planned_questions),
                "questions": [q.model_dump() for q in planned_questions],
            }
            interview.question_plan = plan_dict

            for idx, q in enumerate(planned_questions, start=1):
                db.add(
                    Question(
                        interview_id=interview.id,
                        sequence_number=idx,
                        question_text=q.question_text,
                        category=q.category,
                        difficulty=q.difficulty,
                        competency=q.competency,
                        relevance_reason=q.why_relevant,
                        evaluation_criteria=q.evaluation_criteria,
                    )
                )

            interview.status = "ready"
            interview.error_message = None
            db.commit()
            db.refresh(interview)
            logger.info(
                "Interview plan ready",
                extra={
                    "interview_id": str(interview.id),
                    "extra_fields": {"question_count": len(planned_questions), "mode": mode},
                },
            )
            return interview
        except AppError as exc:
            interview.status = "failed"
            interview.error_message = exc.message[:500]
            db.commit()
            raise

    @staticmethod
    def _deduplicate_questions(questions: list[Any], limit: int) -> list[Any]:
        seen: set[str] = set()
        unique: list[Any] = []
        for q in questions:
            norm = " ".join(q.question_text.lower().split())
            if norm not in seen:
                seen.add(norm)
                unique.append(q)
            if len(unique) >= limit:
                break
        return unique
