"""Initial database schema for AI Interviewer.

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-14 00:00:00
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

json_type = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "candidates",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(80), nullable=False),
        sa.Column("target_role", sa.String(120), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "resumes",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("candidate_id", sa.Uuid(as_uuid=True), sa.ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False),
        sa.Column("original_filename", sa.String(255), nullable=False),
        sa.Column("storage_key", sa.String(128), nullable=False),
        sa.Column("extracted_text", sa.Text(), nullable=True),
        sa.Column("structured_profile", json_type, nullable=True),
        sa.Column("processing_status", sa.String(32), nullable=False),
        sa.Column("error_message", sa.String(500), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_resumes_candidate_id", "resumes", ["candidate_id"])

    op.create_table(
        "interviews",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("candidate_id", sa.Uuid(as_uuid=True), sa.ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False),
        sa.Column("resume_id", sa.Uuid(as_uuid=True), sa.ForeignKey("resumes.id", ondelete="SET NULL"), nullable=True),
        sa.Column("mode", sa.String(16), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("question_plan", json_type, nullable=True),
        sa.Column("current_question_index", sa.Integer(), nullable=False),
        sa.Column("conversation_history", json_type, nullable=False),
        sa.Column("rubric_weights", json_type, nullable=True),
        sa.Column("video_session_id", sa.String(128), nullable=True),
        sa.Column("error_message", sa.String(500), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_interviews_candidate_id", "interviews", ["candidate_id"])
    op.create_index("ix_interviews_status", "interviews", ["status"])

    op.create_table(
        "questions",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("interview_id", sa.Uuid(as_uuid=True), sa.ForeignKey("interviews.id", ondelete="CASCADE"), nullable=False),
        sa.Column("sequence_number", sa.Integer(), nullable=False),
        sa.Column("question_text", sa.Text(), nullable=False),
        sa.Column("category", sa.String(64), nullable=False),
        sa.Column("difficulty", sa.String(16), nullable=False),
        sa.Column("competency", sa.String(120), nullable=False),
        sa.Column("relevance_reason", sa.Text(), nullable=True),
        sa.Column("evaluation_criteria", json_type, nullable=True),
        sa.UniqueConstraint("interview_id", "sequence_number", name="uq_questions_interview_seq"),
    )
    op.create_index("ix_questions_interview_id", "questions", ["interview_id"])

    op.create_table(
        "answers",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("interview_id", sa.Uuid(as_uuid=True), sa.ForeignKey("interviews.id", ondelete="CASCADE"), nullable=False),
        sa.Column("question_id", sa.Uuid(as_uuid=True), sa.ForeignKey("questions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("answer_text", sa.Text(), nullable=False),
        sa.Column("answer_source", sa.String(16), nullable=False),
        sa.Column("interviewer_ack", sa.Text(), nullable=True),
        sa.Column("submitted_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("evaluation", json_type, nullable=True),
        sa.UniqueConstraint("interview_id", "question_id", name="uq_answers_interview_question"),
    )
    op.create_index("ix_answers_interview_id", "answers", ["interview_id"])

    op.create_table(
        "reports",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("interview_id", sa.Uuid(as_uuid=True), sa.ForeignKey("interviews.id", ondelete="CASCADE"), nullable=False, unique=True),
        sa.Column("overall_score", sa.Float(), nullable=False),
        sa.Column("category_scores", json_type, nullable=False),
        sa.Column("performance_summary", sa.Text(), nullable=False),
        sa.Column("strengths", json_type, nullable=False),
        sa.Column("improvements", json_type, nullable=False),
        sa.Column("recommendations", json_type, nullable=False),
        sa.Column("question_feedback", json_type, nullable=False),
        sa.Column("suggested_topics", json_type, nullable=False),
        sa.Column("practice_plan", json_type, nullable=False),
        sa.Column("answered_count", sa.Integer(), nullable=False),
        sa.Column("total_questions", sa.Integer(), nullable=False),
        sa.Column("completion_status", sa.String(32), nullable=False),
        sa.Column("generated_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("reports")
    op.drop_index("ix_answers_interview_id", table_name="answers")
    op.drop_table("answers")
    op.drop_index("ix_questions_interview_id", table_name="questions")
    op.drop_table("questions")
    op.drop_index("ix_interviews_status", table_name="interviews")
    op.drop_index("ix_interviews_candidate_id", table_name="interviews")
    op.drop_table("interviews")
    op.drop_index("ix_resumes_candidate_id", table_name="resumes")
    op.drop_table("resumes")
    op.drop_table("candidates")
