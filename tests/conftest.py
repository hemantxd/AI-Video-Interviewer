from pathlib import Path
from typing import Any

import fitz
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.api.dependencies import get_embedding_client, get_llm_client, get_video_adapter
from app.core.config import Settings, get_settings
from app.core.database import Base, build_engine, get_db
from app.core.exceptions import LLMRateLimitError
from app.core.security import rate_limiter
from app.integrations.beyond_presence import PRIVACY_NOTICE
from app.main import create_app
from app.schemas.evaluation import AnswerEvaluationLLMOutput, FinalReportSynthesisLLMOutput
from app.schemas.interview import (
    InterviewerTurnLLMOutput,
    InterviewPlanLLMOutput,
    PlannedQuestionSchema,
    VideoSessionResponse,
)
from app.schemas.resume import ExperienceEntry, ProjectEntry, StructuredResumeProfile


def make_sample_pdf_bytes(text: str) -> bytes:
    """Create a real text-based PDF in memory using PyMuPDF."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class FakeLLMClient:
    """Deterministic fake LLM client for integration and E2E tests."""

    def __init__(self) -> None:
        self.fail_on_turn = False
        self.fail_on_eval = False
        self.eval_calls = 0
        self.last_profile: dict[str, Any] | None = None
        self.last_rag_context = ""
        self.last_reference_context = ""

    def analyze_resume(
        self, *, candidate_name: str, target_role: str, resume_text: str
    ) -> StructuredResumeProfile:
        return StructuredResumeProfile(
            candidate_name_detected=candidate_name,
            professional_summary=f"Experienced candidate targeting {target_role} with Python and API skills.",
            skills_by_category={"Languages": ["Python", "SQL"], "Frameworks": ["FastAPI", "React"]},
            relevant_experience=[
                ExperienceEntry(
                    role_title="Backend Engineer",
                    organization="Acme Tech",
                    duration="2023-2026",
                    highlights=["Built REST APIs with FastAPI and PostgreSQL"],
                )
            ],
            projects_and_technologies=[
                ProjectEntry(
                    name="RAG Assistant",
                    description="Document retrieval pipeline",
                    technologies=["Python", "FastAPI", "PostgreSQL"],
                )
            ],
            education=["B.S. Computer Science"],
            certifications=[],
            notable_achievements=["Reduced p95 API latency by 40%"],
            seniority_estimate="mid",
            seniority_confidence="high",
            areas_to_validate=["Database transaction handling", "LLM error resilience"],
            question_opportunities=["Deep dive on RAG Assistant architecture"],
            potential_gaps=["Limited Kubernetes experience"],
        )

    def generate_interview_plan(
        self,
        *,
        candidate_name: str,
        target_role: str,
        structured_profile: dict[str, Any],
        question_count: int,
        rag_context: str = "",
    ) -> InterviewPlanLLMOutput:
        self.last_profile = structured_profile
        self.last_rag_context = rag_context
        categories = ["warmup", "warmup", "technical", "technical", "technical", "project_deep_dive", "project_deep_dive", "behavioral"]
        difficulties = ["easy", "easy", "medium", "medium", "hard", "medium", "hard", "medium"]
        questions: list[PlannedQuestionSchema] = []
        for idx in range(question_count):
            cat = categories[idx % len(categories)]
            diff = difficulties[idx % len(difficulties)]
            questions.append(
                PlannedQuestionSchema(
                    question_text=f"Question {idx + 1} ({cat}): Explain your approach to {target_role} topic #{idx + 1}?",
                    category=cat,  # type: ignore[arg-type]
                    difficulty=diff,  # type: ignore[arg-type]
                    competency=f"Competency {idx + 1}",
                    why_relevant="Grounded in candidate resume and target role.",
                    evaluation_criteria=["Clarity", "Concrete examples", "Trade-offs"],
                )
            )
        return InterviewPlanLLMOutput(
            role_focus_summary=f"Personalized interview plan for {target_role}",
            questions=questions,
        )

    def generate_interviewer_response(
        self,
        *,
        candidate_name: str,
        target_role: str,
        answered_question: str,
        candidate_answer: str,
        next_question: str | None,
    ) -> InterviewerTurnLLMOutput:
        if self.fail_on_turn:
            raise LLMRateLimitError("Simulated Groq rate limit during turn")
        return InterviewerTurnLLMOutput(
            acknowledgement="Thanks for walking through those details.",
            transition="Let's move on to the next topic." if next_question else None,
        )

    def evaluate_answer(
        self,
        *,
        target_role: str,
        question_text: str,
        category: str,
        difficulty: str,
        competency: str,
        evaluation_criteria: list[str] | dict[str, Any] | None,
        answer_text: str,
        reference_context: str = "",
    ) -> AnswerEvaluationLLMOutput:
        self.last_reference_context = reference_context
        self.eval_calls += 1
        if self.fail_on_eval:
            raise LLMRateLimitError("Simulated Groq rate limit during evaluation")
        return AnswerEvaluationLLMOutput(
            score_out_of_10=8.0,
            what_went_well=["Clear structure", "Mentioned relevant Python details"],
            what_was_missing_or_incorrect=["Could discuss edge-case latency metrics"],
            concise_explanation="Solid explanation backed by practical experience.",
            suggested_improvement="Add concrete benchmarks when describing optimizations.",
            relevant_competency=competency,
            dimension_scores={
                "technical_knowledge": 80.0,
                "problem_solving": 80.0,
                "communication": 85.0,
                "practical_experience": 75.0,
                "role_alignment": 80.0,
            },
        )

    def generate_final_report(
        self,
        *,
        candidate_name: str,
        target_role: str,
        overall_score: float,
        category_scores: dict[str, float],
        answered_count: int,
        total_questions: int,
        question_evaluations: list[dict[str, Any]],
    ) -> FinalReportSynthesisLLMOutput:
        return FinalReportSynthesisLLMOutput(
            performance_summary=f"{candidate_name} demonstrated strong fundamentals for {target_role}.",
            top_strengths=["Clear communication", "Practical API design experience"],
            improvement_areas=["Quantify system trade-offs more explicitly"],
            recommendations=["Practice system design failure modes"],
            suggested_topics=["FastAPI concurrency", "PostgreSQL indexing"],
            recommended_practice_plan=["Complete 2 timed backend system design drills"],
        )


class FakeVideoAdapter:
    def __init__(self, available: bool = False) -> None:
        self._available = available
        self.transcript_messages: list[dict[str, str]] = []

    @property
    def is_configured(self) -> bool:
        return self._available

    def create_session(
        self,
        *,
        interview_id: Any,
        candidate_name: str,
        target_role: str,
        questions: list[str] | None = None,
        resume_summary: str | None = None,
    ) -> VideoSessionResponse:
        if not self._available:
            return VideoSessionResponse(
                interview_id=interview_id,
                available=False,
                fallback_to_text=True,
                message="Beyond Presence unavailable; switch to Text Interview mode.",
                privacy_notice=PRIVACY_NOTICE,
            )
        return VideoSessionResponse(
            interview_id=interview_id,
            available=True,
            session_id="bp_session_123",
            agent_id="bp_agent_123",
            embed_url="https://bey.chat/bp_agent_123",
            livekit_url="wss://example.livekit.cloud",
            livekit_token="token_abc",
            fallback_to_text=True,
            message="Beyond Presence video session initialized.",
            privacy_notice=PRIVACY_NOTICE,
        )

    def fetch_transcript(
        self,
        *,
        agent_id: str | None,
        conversation_id: str | None = None,
    ) -> tuple[str | None, list[dict[str, str]]]:
        return conversation_id or "conv_123", self.transcript_messages

    def delete_agent(self, agent_id: str | None) -> None:
        return None


@pytest.fixture()
def test_context(tmp_path: Path):
    rate_limiter.reset()
    db_path = tmp_path / "test_ai_interviewer.db"
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    test_settings = Settings(
        app_env="test",
        database_url=f"sqlite+pysqlite:///{db_path}",
        groq_api_key="test-key",
        upload_dir=str(upload_dir),
        max_upload_size_mb=5,
        rate_limit_per_minute=200,
        upload_rate_limit_per_minute=50,
    )
    engine = build_engine(test_settings.database_url)
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    fake_llm = FakeLLMClient()
    fake_video = FakeVideoAdapter(available=False)

    app = create_app()

    def override_get_db():
        db: Session = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    app.dependency_overrides[get_video_adapter] = lambda: fake_video

    with TestClient(app) as client:
        yield {
            "client": client,
            "llm": fake_llm,
            "video": fake_video,
            "settings": test_settings,
            "upload_dir": upload_dir,
            "session_factory": TestingSessionLocal,
        }

    engine.dispose()
