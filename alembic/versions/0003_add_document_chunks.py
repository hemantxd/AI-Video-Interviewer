"""Add document_chunks table for Gemini RAG embeddings.

Revision ID: 0003_document_chunks
Revises: 0002_users_auth
Create Date: 2026-12-23 00:00:00
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003_document_chunks"
down_revision: Union[str, None] = "0002_users_auth"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

json_type = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "document_chunks",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("doc_group_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("user_id", sa.Uuid(as_uuid=True), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=True),
        sa.Column("resume_id", sa.Uuid(as_uuid=True), sa.ForeignKey("resumes.id", ondelete="CASCADE"), nullable=True),
        sa.Column("interview_id", sa.Uuid(as_uuid=True), sa.ForeignKey("interviews.id", ondelete="CASCADE"), nullable=True),
        sa.Column("source_type", sa.String(32), nullable=False),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("role_tag", sa.String(120), nullable=True),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", json_type, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_doc_chunks_user_source", "document_chunks", ["user_id", "source_type"])
    op.create_index("ix_doc_chunks_resume_id", "document_chunks", ["resume_id"])
    op.create_index("ix_doc_chunks_interview_id", "document_chunks", ["interview_id"])
    op.create_index("ix_doc_chunks_doc_group", "document_chunks", ["doc_group_id"])


def downgrade() -> None:
    op.drop_index("ix_doc_chunks_doc_group", table_name="document_chunks")
    op.drop_index("ix_doc_chunks_interview_id", table_name="document_chunks")
    op.drop_index("ix_doc_chunks_resume_id", table_name="document_chunks")
    op.drop_index("ix_doc_chunks_user_source", table_name="document_chunks")
    op.drop_table("document_chunks")
