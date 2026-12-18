from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import (
    AppError,
    InvalidStateTransitionError,
    NotFoundError,
    ValidationAppError,
)
from app.core.logging import get_logger
from app.core.security import resolve_safe_upload_path
from app.integrations.groq_client import LLMServiceProtocol
from app.models.answer import Answer
from app.models.candidate import Candidate
from app.models.interview import Interview
from app.models.question import Question
from app.models.resume import Resume
from app.schemas.interview import (
    AnswerSubmitResponse,
    InterviewDeleteResponse,
    NextQuestionOut,
)
from app.services.interview_planner import can_transition

logger = get_logger(__name__)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class InterviewEngineService:
    """Manages interview state transitions, single-question turn flow, and idempotent answer persistence."""

    def __init__(self, settings: Settings, llm_client: LLMServiceProtocol) -> None:
        self.settings = settings
        self.llm_client = llm_client

    def get_interview(self, db: Session, interview_id: UUID) -> Interview:
        interview = db.get(Interview, interview_id)
        if not interview:
            raise NotFoundError("Interview not found.", error_code="interview_not_found")
        return interview

    def start_interview(self, db: Session, interview_id: UUID) -> Interview:
        interview = self.get_interview(db, interview_id)
        if not can_transition(interview.status, "in_progress"):
            raise InvalidStateTransitionError(
                f"Cannot start interview from status '{interview.status}'. Only 'ready' interviews can be started.",
                details={"current_status": interview.status},
            )
        questions = self._get_ordered_questions(db, interview.id)
        if not questions:
            raise InvalidStateTransitionError("Interview has no planned questions.")

        candidate = db.get(Candidate, interview.candidate_id)
        candidate_name = candidate.name if candidate else "Candidate"
        target_role = candidate.target_role if candidate else "your target role"
        first_q = questions[0]

        greeting = (
            f"Hello {candidate_name}, welcome to your mock interview for {target_role}. "
            "I will ask one question at a time. Let's begin."
        )
        history = list(interview.conversation_history or [])
        history.append({"role": "interviewer", "type": "greeting", "content": greeting})
        history.append(
            {
                "role": "interviewer",
                "type": "question",
                "question_id": str(first_q.id),
                "sequence_number": first_q.sequence_number,
                "content": first_q.question_text,
            }
        )

        interview.status = "in_progress"
        interview.current_question_index = 0
        interview.started_at = utcnow()
        interview.conversation_history = history
        db.commit()
        db.refresh(interview)
        logger.info("Interview started", extra={"interview_id": str(interview.id)})
        return interview

    def get_current_question(self, db: Session, interview_id: UUID) -> tuple[Interview, Question | None, int]:
        interview = self.get_interview(db, interview_id)
        questions = self._get_ordered_questions(db, interview.id)
        total = len(questions)
        if interview.status not in {"ready", "in_progress"}:
            return interview, None, total
        if interview.current_question_index < 0 or interview.current_question_index >= total:
            return interview, None, total
        return interview, questions[interview.current_question_index], total

    def submit_answer(
        self,
        db: Session,
        *,
        interview_id: UUID,
        question_id: UUID,
        answer_text: str,
        answer_source: str = "text",
    ) -> AnswerSubmitResponse:
        if len(answer_text) > self.settings.max_answer_chars:
            raise ValidationAppError(
                f"Answer exceeds the maximum length of {self.settings.max_answer_chars} characters.",
                error_code="answer_too_long",
            )

        interview = self.get_interview(db, interview_id)
        questions = self._get_ordered_questions(db, interview.id)

        # Idempotency check: if this question already has a saved answer in this interview,
        # return the persisted result without duplicating turns or re-advancing state.
        existing_answer = db.execute(
            select(Answer).where(
                Answer.interview_id == interview.id,
                Answer.question_id == question_id,
            )
        ).scalar_one_or_none()

        if existing_answer is not None:
            answered_question = next((q for q in questions if q.id == question_id), None)
            next_q = self._find_next_question_after(questions, answered_question)
            return AnswerSubmitResponse(
                answer_id=existing_answer.id,
                saved=True,
                acknowledgement=existing_answer.interviewer_ack,
                next_question=self._to_next_question_out(next_q),
                interview_status=interview.status,
                idempotent_replay=True,
            )

        if interview.status != "in_progress":
            raise InvalidStateTransitionError(
                f"Cannot submit answers when interview status is '{interview.status}'.",
                details={"current_status": interview.status},
            )

        if interview.current_question_index >= len(questions):
            raise InvalidStateTransitionError("All planned questions have already been answered.")

        expected_question = questions[interview.current_question_index]
        if expected_question.id != question_id:
            raise ValidationAppError(
                "Submitted question_id does not match the expected current question.",
                error_code="unexpected_question_id",
                details={"expected_question_id": str(expected_question.id)},
            )

        # Persist answer and advance question index in a transaction BEFORE calling the LLM.
        answer = Answer(
            interview_id=interview.id,
            question_id=expected_question.id,
            answer_text=answer_text,
            answer_source=answer_source,
            submitted_at=utcnow(),
        )
        db.add(answer)

        next_index = interview.current_question_index + 1
        next_question = questions[next_index] if next_index < len(questions) else None
        interview.current_question_index = next_index

        history = list(interview.conversation_history or [])
        history.append(
            {
                "role": "candidate",
                "question_id": str(expected_question.id),
                "sequence_number": expected_question.sequence_number,
                "content": answer_text,
                "source": answer_source,
            }
        )
        interview.conversation_history = history
        db.commit()
        db.refresh(answer)
        db.refresh(interview)

        # Now request the interviewer acknowledgement from Groq.
        # If Groq fails, the answer remains safely persisted in the database!
        candidate = db.get(Candidate, interview.candidate_id)
        candidate_name = candidate.name if candidate else "Candidate"
        target_role = candidate.target_role if candidate else "Target Role"

        acknowledgement_text: str | None = None
        try:
            turn = self.llm_client.generate_interviewer_response(
                candidate_name=candidate_name,
                target_role=target_role,
                answered_question=expected_question.question_text,
                candidate_answer=answer_text,
                next_question=next_question.question_text if next_question else None,
            )
            parts = [turn.acknowledgement.strip()]
            if turn.transition and next_question is not None:
                parts.append(turn.transition.strip())
            acknowledgement_text = " ".join(p for p in parts if p)
        except AppError as exc:
            logger.warning(
                "Interviewer turn generation failed after answer was saved",
                extra={"interview_id": str(interview.id), "extra_fields": {"error_code": exc.error_code}},
            )
            # Graceful non-blocking fallback so the candidate never loses momentum or saved answers
            acknowledgement_text = (
                "Thank you for your response. Let's continue to the next question."
                if next_question is not None
                else "Thank you for your final response. We are ready to generate your evaluation report."
            )

        answer.interviewer_ack = acknowledgement_text
        updated_history = list(interview.conversation_history or [])
        updated_history.append(
            {
                "role": "interviewer",
                "type": "acknowledgement",
                "content": acknowledgement_text,
            }
        )
        if next_question is not None:
            updated_history.append(
                {
                    "role": "interviewer",
                    "type": "question",
                    "question_id": str(next_question.id),
                    "sequence_number": next_question.sequence_number,
                    "content": next_question.question_text,
                }
            )
        else:
            # All planned questions answered -> move to evaluating state
            interview.status = "evaluating"
            interview.ended_at = utcnow()

        interview.conversation_history = updated_history
        db.commit()
        db.refresh(interview)

        return AnswerSubmitResponse(
            answer_id=answer.id,
            saved=True,
            acknowledgement=acknowledgement_text,
            next_question=self._to_next_question_out(next_question),
            interview_status=interview.status,
            idempotent_replay=False,
        )

    def end_interview(self, db: Session, interview_id: UUID, *, reason: str = "early_exit") -> Interview:
        interview = self.get_interview(db, interview_id)
        if interview.status in {"completed", "evaluating", "abandoned"}:
            return interview

        if interview.status == "ready" and reason == "abandoned":
            interview.status = "abandoned"
            interview.ended_at = utcnow()
            db.commit()
            db.refresh(interview)
            return interview

        if not can_transition(interview.status, "evaluating") and not can_transition(interview.status, "abandoned"):
            raise InvalidStateTransitionError(
                f"Cannot end interview from status '{interview.status}'.",
                details={"current_status": interview.status},
            )

        if reason == "abandoned":
            interview.status = "abandoned"
        else:
            interview.status = "evaluating"
        interview.ended_at = utcnow()
        db.commit()
        db.refresh(interview)
        logger.info(
            "Interview ended",
            extra={"interview_id": str(interview.id), "extra_fields": {"status": interview.status, "reason": reason}},
        )
        return interview

    def sync_video_transcript(
        self,
        db: Session,
        interview: Interview,
        *,
        messages: list[dict],
        conversation_id: str | None = None,
    ) -> int:
        """Persist spoken Beyond Presence transcript messages as Answer rows for evaluation."""
        if not messages:
            return 0

        questions = self._get_ordered_questions(db, interview.id)
        existing_qids = {
            ans.question_id
            for ans in db.execute(select(Answer).where(Answer.interview_id == interview.id)).scalars()
        }
        user_turns = [
            (m.get("message") or "").strip()
            for m in messages
            if m.get("sender") == "user" and (m.get("message") or "").strip()
        ]

        saved_count = 0
        unanswered_questions = [q for q in questions if q.id not in existing_qids]
        for idx, q in enumerate(unanswered_questions):
            if idx >= len(user_turns):
                break
            answer_text = user_turns[idx][: self.settings.max_answer_chars]
            db.add(
                Answer(
                    interview_id=interview.id,
                    question_id=q.id,
                    answer_text=answer_text,
                    answer_source="transcript",
                    submitted_at=utcnow(),
                )
            )
            saved_count += 1

        # If candidate spoke more turns than questions, append extra context to the last answered question
        if len(user_turns) > len(unanswered_questions) and unanswered_questions:
            extra_turns = " ".join(user_turns[len(unanswered_questions) :])
            last_q = unanswered_questions[-1]
            last_ans = db.execute(
                select(Answer).where(Answer.interview_id == interview.id, Answer.question_id == last_q.id)
            ).scalar_one_or_none()
            if last_ans is not None:
                last_ans.answer_text = f"{last_ans.answer_text}\n\n{extra_turns}"[: self.settings.max_answer_chars]

        transcript_history = [
            {
                "role": "interviewer" if m.get("sender") == "ai" else "candidate",
                "type": "transcript",
                "content": (m.get("message") or "").strip(),
                "source": "transcript",
            }
            for m in messages
            if (m.get("message") or "").strip()
        ]
        if transcript_history:
            interview.conversation_history = transcript_history
        if conversation_id:
            plan = dict(interview.question_plan or {})
            bey_meta = dict(plan.get("_bey") or {})
            bey_meta["conversation_id"] = conversation_id
            plan["_bey"] = bey_meta
            interview.question_plan = plan
            interview.video_session_id = conversation_id
        interview.current_question_index = min(len(questions), len(existing_qids) + saved_count)
        db.commit()
        db.refresh(interview)
        return saved_count

    def delete_interview(
        self,
        db: Session,
        interview_id: UUID,
        *,
        delete_resume: bool = True,
    ) -> InterviewDeleteResponse:
        interview = self.get_interview(db, interview_id)
        resume_id = interview.resume_id
        db.delete(interview)
        db.commit()

        resume_deleted = False
        if delete_resume and resume_id is not None:
            remaining_refs = db.execute(
                select(Interview.id).where(Interview.resume_id == resume_id)
            ).first()
            if remaining_refs is None:
                resume = db.get(Resume, resume_id)
                if resume is not None:
                    try:
                        path = resolve_safe_upload_path(self.settings.upload_path, resume.storage_key)
                        if path.exists():
                            path.unlink()
                    except Exception:
                        logger.warning("Failed removing resume file during cleanup")
                    resume.extracted_text = None
                    resume.structured_profile = None
                    resume.processing_status = "deleted"
                    resume.deleted_at = utcnow()
                    db.commit()
                    resume_deleted = True

        return InterviewDeleteResponse(
            interview_id=interview_id,
            deleted=True,
            resume_deleted=resume_deleted,
            message="Interview data deleted successfully.",
        )

    @staticmethod
    def _get_ordered_questions(db: Session, interview_id: UUID) -> list[Question]:
        return list(
            db.execute(
                select(Question)
                .where(Question.interview_id == interview_id)
                .order_by(Question.sequence_number)
            ).scalars()
        )

    @staticmethod
    def _find_next_question_after(questions: list[Question], current: Question | None) -> Question | None:
        if current is None:
            return None
        for idx, q in enumerate(questions):
            if q.id == current.id and idx + 1 < len(questions):
                return questions[idx + 1]
        return None

    @staticmethod
    def _to_next_question_out(question: Question | None) -> NextQuestionOut | None:
        if question is None:
            return None
        return NextQuestionOut(
            question_id=question.id,
            sequence_number=question.sequence_number,
            text=question.question_text,
            category=question.category,
            difficulty=question.difficulty,
            competency=question.competency,
        )
