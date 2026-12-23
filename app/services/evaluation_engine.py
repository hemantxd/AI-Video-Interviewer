from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.exceptions import AppError, InvalidStateTransitionError, NotFoundError
from app.core.logging import get_logger
from app.integrations.groq_client import LLMServiceProtocol
from app.models.answer import Answer
from app.models.candidate import Candidate
from app.models.interview import Interview
from app.models.question import Question
from app.schemas.evaluation import AnswerEvaluationLLMOutput
from app.services.rag_service import RAGService

logger = get_logger(__name__)

DEFAULT_RUBRIC_WEIGHTS: dict[str, float] = {
    "technical_knowledge": 0.30,
    "problem_solving": 0.20,
    "communication": 0.15,
    "practical_experience": 0.20,
    "role_alignment": 0.15,
}

DIMENSIONS = tuple(DEFAULT_RUBRIC_WEIGHTS.keys())


def clamp_score(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, float(value)))


def compute_weighted_scores(
    *,
    answered_evaluations: list[dict[str, Any]],
    total_questions: int,
    rubric_weights: dict[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    """
    Deterministic Python calculation of category scores and overall weighted score.
    Unanswered questions contribute 0 so missing answers are never treated as correct.
    """
    weights = rubric_weights or DEFAULT_RUBRIC_WEIGHTS
    if total_questions <= 0 or not answered_evaluations:
        return 0.0, {dim: 0.0 for dim in DIMENSIONS}

    category_totals: dict[str, float] = {dim: 0.0 for dim in DIMENSIONS}
    for evaluation in answered_evaluations:
        dim_scores = evaluation.get("dimension_scores") or {}
        for dim in DIMENSIONS:
            raw = dim_scores.get(dim, 0.0)
            category_totals[dim] += clamp_score(raw, 0.0, 100.0)

    category_scores = {
        dim: round(category_totals[dim] / total_questions, 2)
        for dim in DIMENSIONS
    }
    overall_score = round(
        sum(category_scores[dim] * float(weights.get(dim, DEFAULT_RUBRIC_WEIGHTS[dim])) for dim in DIMENSIONS),
        2,
    )
    return overall_score, category_scores


class EvaluationEngineService:
    """Evaluates candidate answers using Groq and computes deterministic weighted scores."""

    def __init__(
        self,
        llm_client: LLMServiceProtocol,
        rag_service: RAGService | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.rag_service = rag_service

    def evaluate_interview_answers(self, db: Session, interview: Interview) -> list[tuple[Question, Answer | None]]:
        if interview.status not in {"evaluating", "failed", "in_progress"}:
            raise InvalidStateTransitionError(
                f"Cannot evaluate interview in status '{interview.status}'.",
                details={"current_status": interview.status},
            )

        if interview.status in {"in_progress", "failed"}:
            interview.status = "evaluating"
            interview.error_message = None
            db.commit()

        candidate = db.get(Candidate, interview.candidate_id)
        if not candidate:
            raise NotFoundError("Candidate not found.", error_code="candidate_not_found")

        questions = list(
            db.execute(
                select(Question)
                .where(Question.interview_id == interview.id)
                .order_by(Question.sequence_number)
            ).scalars()
        )
        answers = list(
            db.execute(select(Answer).where(Answer.interview_id == interview.id)).scalars()
        )
        answer_by_qid = {ans.question_id: ans for ans in answers}

        pairs: list[tuple[Question, Answer | None]] = []
        for q in questions:
            ans = answer_by_qid.get(q.id)
            if ans is not None and ans.evaluation is None:
                try:
                    reference_context = ""
                    if self.rag_service and self.rag_service.is_enabled:
                        query_text = f"{candidate.target_role} {q.competency} {q.question_text[:200]}"
                        reference_context = self.rag_service.retrieve_context(
                            db,
                            query=query_text,
                            user_id=interview.user_id or candidate.user_id,
                            resume_id=interview.resume_id,
                            interview_id=interview.id,
                            top_k=2,
                            max_chars=700,
                        )
                    eval_result: AnswerEvaluationLLMOutput = self.llm_client.evaluate_answer(
                        target_role=candidate.target_role,
                        question_text=q.question_text,
                        category=q.category,
                        difficulty=q.difficulty,
                        competency=q.competency,
                        evaluation_criteria=q.evaluation_criteria,
                        answer_text=ans.answer_text,
                        reference_context=reference_context,
                    )
                    # Normalize dimension scores deterministically
                    normalized_dims = {
                        dim: round(clamp_score(eval_result.dimension_scores.get(dim, eval_result.score_out_of_10 * 10), 0.0, 100.0), 2)
                        for dim in DIMENSIONS
                    }
                    eval_payload = eval_result.model_dump()
                    eval_payload["dimension_scores"] = normalized_dims
                    ans.evaluation = eval_payload
                    db.commit()
                except AppError as exc:
                    interview.status = "failed"
                    interview.error_message = exc.message[:500]
                    db.commit()
                    logger.warning(
                        "Answer evaluation interrupted; saved answers preserved",
                        extra={"interview_id": str(interview.id), "extra_fields": {"error_code": exc.error_code}},
                    )
                    raise
            pairs.append((q, ans))

        return pairs
