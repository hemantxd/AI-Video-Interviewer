from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class PlannedQuestionSchema(BaseModel):
    question_text: str = Field(..., min_length=10)
    category: Literal["warmup", "technical", "project_deep_dive", "behavioral"]
    difficulty: Literal["easy", "medium", "hard"]
    competency: str = Field(..., min_length=2, max_length=120)
    why_relevant: str = Field(..., min_length=5)
    evaluation_criteria: list[str] = Field(default_factory=list)


class InterviewPlanLLMOutput(BaseModel):
    role_focus_summary: str
    questions: list[PlannedQuestionSchema] = Field(..., min_length=1)


class InterviewerTurnLLMOutput(BaseModel):
    acknowledgement: str = Field(..., min_length=2, max_length=400)
    transition: str | None = Field(default=None, max_length=300)


class InterviewCreateRequest(BaseModel):
    candidate_id: UUID
    resume_id: UUID
    mode: Literal["text", "video"] = "text"
    question_count: int = Field(default=8, ge=3, le=12)
    job_description: str | None = Field(default=None, max_length=12000)
    rubric_weights: dict[str, float] | None = None

    @field_validator("rubric_weights")
    @classmethod
    def validate_weights(cls, weights: dict[str, float] | None) -> dict[str, float] | None:
        if weights is None:
            return None
        expected_keys = {
            "technical_knowledge",
            "problem_solving",
            "communication",
            "practical_experience",
            "role_alignment",
        }
        if set(weights.keys()) != expected_keys:
            raise ValueError(f"rubric_weights must contain exactly: {sorted(expected_keys)}")
        if any(v < 0 for v in weights.values()):
            raise ValueError("rubric_weights values must be non-negative")
        total = sum(weights.values())
        if not (0.99 <= total <= 1.01 or 99.0 <= total <= 101.0):
            raise ValueError("rubric_weights must sum to 1.0 or 100")
        if total > 1.5:
            return {k: round(v / total, 4) for k, v in weights.items()}
        return weights


class QuestionOut(BaseModel):
    question_id: UUID
    sequence_number: int
    question_text: str
    category: str
    difficulty: str
    competency: str
    relevance_reason: str | None = None
    evaluation_criteria: list[str] | dict[str, Any] | None = None


class CurrentQuestionResponse(BaseModel):
    interview_id: UUID
    interview_status: str
    current_question_index: int
    total_questions: int
    question: QuestionOut | None = None


class InterviewResponse(BaseModel):
    interview_id: UUID
    candidate_id: UUID
    resume_id: UUID | None = None
    mode: str
    status: str
    current_question_index: int
    total_questions: int
    answered_count: int
    questions: list[QuestionOut] = Field(default_factory=list)
    conversation_history: list[dict[str, Any]] = Field(default_factory=list)
    error_message: str | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    created_at: datetime


class AnswerSubmitRequest(BaseModel):
    question_id: UUID
    answer_text: str = Field(..., min_length=1, max_length=8000)
    answer_source: Literal["text", "transcript"] = "text"

    @field_validator("answer_text", mode="before")
    @classmethod
    def strip_answer(cls, value: str) -> str:
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                raise ValueError("Answer text cannot be blank.")
            return cleaned
        return value


class NextQuestionOut(BaseModel):
    question_id: UUID
    sequence_number: int
    text: str
    category: str
    difficulty: str
    competency: str


class AnswerSubmitResponse(BaseModel):
    answer_id: UUID
    saved: bool = True
    acknowledgement: str | None = None
    next_question: NextQuestionOut | None = None
    interview_status: str
    idempotent_replay: bool = False


class InterviewEndRequest(BaseModel):
    reason: Literal["completed", "early_exit", "abandoned"] = "early_exit"


class InterviewDeleteResponse(BaseModel):
    interview_id: UUID
    deleted: bool = True
    resume_deleted: bool = False
    message: str


class VideoSessionRequest(BaseModel):
    consent_granted: bool = False


class VideoSessionResponse(BaseModel):
    interview_id: UUID
    provider: str = "beyond_presence"
    available: bool
    session_id: str | None = None
    agent_id: str | None = None
    embed_url: str | None = None
    livekit_url: str | None = None
    livekit_token: str | None = None
    fallback_to_text: bool = True
    message: str
    privacy_notice: str


class InterviewHistoryItem(BaseModel):
    interview_id: UUID
    candidate_name: str
    target_role: str
    mode: str
    status: str
    overall_score: float | None = None
    answered_count: int
    total_questions: int
    created_at: datetime
