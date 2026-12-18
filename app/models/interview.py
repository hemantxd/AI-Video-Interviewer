import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base, JSONType


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Interview(Base):
    __tablename__ = "interviews"
    __table_args__ = (
        Index("ix_interviews_user_id", "user_id"),
        Index("ix_interviews_candidate_id", "candidate_id"),
        Index("ix_interviews_status", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,
    )
    candidate_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("candidates.id", ondelete="CASCADE"),
        nullable=False,
    )
    resume_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("resumes.id", ondelete="SET NULL"),
        nullable=True,
    )
    mode: Mapped[str] = mapped_column(String(16), default="text", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="draft", nullable=False)
    question_plan: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    current_question_index: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    conversation_history: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, default=list, nullable=False)
    rubric_weights: Mapped[dict[str, float] | None] = mapped_column(JSONType, nullable=True)
    video_session_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    error_message: Mapped[str | None] = mapped_column(String(500), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    user = relationship("User", back_populates="interviews")
    candidate = relationship("Candidate", back_populates="interviews")
    resume = relationship("Resume", back_populates="interviews")
    questions = relationship(
        "Question",
        back_populates="interview",
        cascade="all, delete-orphan",
        order_by="Question.sequence_number",
    )
    answers = relationship(
        "Answer",
        back_populates="interview",
        cascade="all, delete-orphan",
        order_by="Answer.submitted_at",
    )
    report = relationship("Report", back_populates="interview", uselist=False, cascade="all, delete-orphan")
