from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.exceptions import AppError, InvalidStateTransitionError, NotFoundError
from app.core.logging import get_logger
from app.integrations.groq_client import LLMServiceProtocol
from app.models.candidate import Candidate
from app.models.interview import Interview
from app.models.report import Report
from app.schemas.evaluation import QuestionFeedbackOut, ReportResponse
from app.services.evaluation_engine import EvaluationEngineService, compute_weighted_scores
from app.services.rag_service import RAGService

logger = get_logger(__name__)

REPORT_DISCLAIMER = (
    "This report provides AI-generated practice feedback based solely on your interview answers "
    "and resume context. Scores are for preparation guidance only and do not predict hiring outcomes."
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ReportGeneratorService:
    """Generates and retrieves immutable final interview evaluation reports."""

    def __init__(
        self,
        llm_client: LLMServiceProtocol,
        rag_service: RAGService | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.evaluation_engine = EvaluationEngineService(llm_client, rag_service=rag_service)

    def get_or_generate_report(self, db: Session, interview_id: UUID) -> ReportResponse:
        interview = db.get(Interview, interview_id)
        if not interview:
            raise NotFoundError("Interview not found.", error_code="interview_not_found")

        candidate = db.get(Candidate, interview.candidate_id)
        if not candidate:
            raise NotFoundError("Candidate not found.", error_code="candidate_not_found")

        existing = db.execute(
            select(Report).where(Report.interview_id == interview.id)
        ).scalar_one_or_none()
        if existing is not None:
            return self._to_response(existing, interview, candidate)

        if interview.status not in {"evaluating", "failed", "in_progress", "completed"}:
            raise InvalidStateTransitionError(
                f"Report is not available while interview is in '{interview.status}' state.",
                details={"current_status": interview.status},
            )

        pairs = self.evaluation_engine.evaluate_interview_answers(db, interview)
        total_questions = len(pairs)
        answered_pairs = [(q, ans) for q, ans in pairs if ans is not None]
        answered_count = len(answered_pairs)
        is_partial = answered_count < total_questions
        completion_status = "partial" if is_partial else "complete"

        answered_evals = [ans.evaluation for _, ans in answered_pairs if ans and ans.evaluation]
        overall_score, category_scores = compute_weighted_scores(
            answered_evaluations=answered_evals,
            total_questions=total_questions,
            rubric_weights=interview.rubric_weights,
        )

        question_feedback_items: list[dict[str, Any]] = []
        synthesis_input: list[dict[str, Any]] = []
        for q, ans in pairs:
            if ans is not None and ans.evaluation is not None:
                ev = ans.evaluation
                item = {
                    "question_id": str(q.id),
                    "sequence_number": q.sequence_number,
                    "question_text": q.question_text,
                    "category": q.category,
                    "competency": q.competency,
                    "answered": True,
                    "answer_text": ans.answer_text,
                    "score_out_of_10": ev.get("score_out_of_10", 0.0),
                    "what_went_well": ev.get("what_went_well", []),
                    "what_was_missing_or_incorrect": ev.get("what_was_missing_or_incorrect", []),
                    "explanation": ev.get("concise_explanation", ""),
                    "suggested_improvement": ev.get("suggested_improvement", ""),
                }
            else:
                item = {
                    "question_id": str(q.id),
                    "sequence_number": q.sequence_number,
                    "question_text": q.question_text,
                    "category": q.category,
                    "competency": q.competency,
                    "answered": False,
                    "answer_text": None,
                    "score_out_of_10": None,
                    "what_went_well": [],
                    "what_was_missing_or_incorrect": ["Question was not answered before the session ended."],
                    "explanation": "Unanswered question; counted as 0 in overall weighted scoring.",
                    "suggested_improvement": "Practice answering this question concisely with concrete examples.",
                }
            question_feedback_items.append(item)
            synthesis_input.append(
                {
                    "sequence_number": q.sequence_number,
                    "category": q.category,
                    "competency": q.competency,
                    "answered": item["answered"],
                    "score_out_of_10": item["score_out_of_10"],
                    "explanation": item["explanation"],
                }
            )

        if answered_count == 0:
            summary = (
                f"This interview ended before any questions were answered (0 of {total_questions} completed). "
                "Complete at least one question to receive detailed technical and communication feedback."
            )
            strengths = ["Initiated an interview practice session for the target role."]
            improvements = ["Answer at least a few questions so the evaluator can assess your responses."]
            recommendations = ["Start a new practice interview and complete the warm-up and core questions."]
            suggested_topics = [candidate.target_role]
            practice_plan = ["Try a short 3-5 question practice round first to build momentum."]
        else:
            try:
                synthesis = self.llm_client.generate_final_report(
                    candidate_name=candidate.name,
                    target_role=candidate.target_role,
                    overall_score=overall_score,
                    category_scores=category_scores,
                    answered_count=answered_count,
                    total_questions=total_questions,
                    question_evaluations=synthesis_input,
                )
                summary = synthesis.performance_summary
                strengths = synthesis.top_strengths
                improvements = synthesis.improvement_areas
                recommendations = synthesis.recommendations
                suggested_topics = synthesis.suggested_topics
                practice_plan = synthesis.recommended_practice_plan
            except AppError as exc:
                interview.status = "failed"
                interview.error_message = exc.message[:500]
                db.commit()
                raise

        if is_partial and "partial" not in summary.lower() and "unanswered" not in summary.lower():
            summary = (
                f"Partial Interview Report ({answered_count} of {total_questions} questions answered): "
                + summary
            )

        report = Report(
            interview_id=interview.id,
            overall_score=overall_score,
            category_scores=category_scores,
            performance_summary=summary,
            strengths=strengths,
            improvements=improvements,
            recommendations=recommendations,
            question_feedback=question_feedback_items,
            suggested_topics=suggested_topics,
            practice_plan=practice_plan,
            answered_count=answered_count,
            total_questions=total_questions,
            completion_status=completion_status,
            generated_at=utcnow(),
        )
        db.add(report)
        interview.status = "completed"
        interview.error_message = None
        if interview.ended_at is None:
            interview.ended_at = utcnow()
        db.commit()
        db.refresh(report)
        logger.info(
            "Report generated",
            extra={
                "interview_id": str(interview.id),
                "extra_fields": {"overall_score": overall_score, "completion_status": completion_status},
            },
        )
        return self._to_response(report, interview, candidate)

    @staticmethod
    def _to_response(report: Report, interview: Interview, candidate: Candidate) -> ReportResponse:
        disclaimer = REPORT_DISCLAIMER
        if report.completion_status == "partial":
            disclaimer = (
                f"Partial Interview Notice: {report.answered_count} of {report.total_questions} planned "
                "questions were answered; unanswered questions are marked as unanswered and scored 0. "
                + REPORT_DISCLAIMER
            )
        feedback_out = [QuestionFeedbackOut.model_validate(item) for item in report.question_feedback]
        return ReportResponse(
            report_id=report.id,
            interview_id=interview.id,
            candidate_name=candidate.name,
            target_role=candidate.target_role,
            mode=interview.mode,
            overall_score=report.overall_score,
            category_scores=report.category_scores,
            performance_summary=report.performance_summary,
            strengths=report.strengths,
            improvements=report.improvements,
            recommendations=report.recommendations,
            suggested_topics=report.suggested_topics,
            practice_plan=report.practice_plan,
            question_feedback=feedback_out,
            answered_count=report.answered_count,
            total_questions=report.total_questions,
            completion_status="partial" if report.completion_status == "partial" else "complete",
            is_partial=report.completion_status == "partial",
            disclaimer=disclaimer,
            generated_at=report.generated_at,
        )
