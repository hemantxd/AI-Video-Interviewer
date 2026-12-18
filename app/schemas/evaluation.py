from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class AnswerEvaluationLLMOutput(BaseModel):
    score_out_of_10: float = Field(..., ge=0.0, le=10.0)
    what_went_well: list[str] = Field(default_factory=list)
    what_was_missing_or_incorrect: list[str] = Field(default_factory=list)
    concise_explanation: str
    suggested_improvement: str
    relevant_competency: str
    dimension_scores: dict[str, float] = Field(
        default_factory=lambda: {
            "technical_knowledge": 50.0,
            "problem_solving": 50.0,
            "communication": 50.0,
            "practical_experience": 50.0,
            "role_alignment": 50.0,
        }
    )


class FinalReportSynthesisLLMOutput(BaseModel):
    performance_summary: str
    top_strengths: list[str] = Field(default_factory=list)
    improvement_areas: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    suggested_topics: list[str] = Field(default_factory=list)
    recommended_practice_plan: list[str] = Field(default_factory=list)


class QuestionFeedbackOut(BaseModel):
    question_id: UUID
    sequence_number: int
    question_text: str
    category: str
    competency: str
    answered: bool
    answer_text: str | None = None
    score_out_of_10: float | None = None
    what_went_well: list[str] = Field(default_factory=list)
    what_was_missing_or_incorrect: list[str] = Field(default_factory=list)
    explanation: str
    suggested_improvement: str


class ReportResponse(BaseModel):
    report_id: UUID
    interview_id: UUID
    candidate_name: str
    target_role: str
    mode: str
    overall_score: float
    category_scores: dict[str, float]
    performance_summary: str
    strengths: list[str]
    improvements: list[str]
    recommendations: list[str]
    suggested_topics: list[str]
    practice_plan: list[str]
    question_feedback: list[QuestionFeedbackOut]
    answered_count: int
    total_questions: int
    completion_status: Literal["complete", "partial"]
    is_partial: bool
    disclaimer: str
    generated_at: datetime
