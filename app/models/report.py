import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base, JSONType


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    interview_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("interviews.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )
    overall_score: Mapped[float] = mapped_column(Float, nullable=False)
    category_scores: Mapped[dict[str, float]] = mapped_column(JSONType, nullable=False)
    performance_summary: Mapped[str] = mapped_column(Text, nullable=False)
    strengths: Mapped[list[str]] = mapped_column(JSONType, nullable=False)
    improvements: Mapped[list[str]] = mapped_column(JSONType, nullable=False)
    recommendations: Mapped[list[str]] = mapped_column(JSONType, nullable=False)
    question_feedback: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, nullable=False)
    suggested_topics: Mapped[list[str]] = mapped_column(JSONType, default=list, nullable=False)
    practice_plan: Mapped[list[str]] = mapped_column(JSONType, default=list, nullable=False)
    answered_count: Mapped[int] = mapped_column(Integer, nullable=False)
    total_questions: Mapped[int] = mapped_column(Integer, nullable=False)
    completion_status: Mapped[str] = mapped_column(String(32), nullable=False)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    interview = relationship("Interview", back_populates="report")
