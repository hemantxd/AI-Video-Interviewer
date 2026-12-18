"""Add users table and user_id ownership columns for auth and interview history.

Revision ID: 0002_users_auth
Revises: 0001_initial
Create Date: 2026-12-17 00:00:00
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0002_users_auth"
down_revision: Union[str, None] = "0001_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(80), nullable=False),
        sa.Column("email", sa.String(255), nullable=False),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    with op.batch_alter_table("candidates") as batch_op:
        batch_op.add_column(sa.Column("user_id", sa.Uuid(as_uuid=True), nullable=True))
        batch_op.create_foreign_key("fk_candidates_user_id", "users", ["user_id"], ["id"], ondelete="CASCADE")
        batch_op.create_index("ix_candidates_user_id", ["user_id"])

    with op.batch_alter_table("interviews") as batch_op:
        batch_op.add_column(sa.Column("user_id", sa.Uuid(as_uuid=True), nullable=True))
        batch_op.create_foreign_key("fk_interviews_user_id", "users", ["user_id"], ["id"], ondelete="CASCADE")
        batch_op.create_index("ix_interviews_user_id", ["user_id"])


def downgrade() -> None:
    with op.batch_alter_table("interviews") as batch_op:
        batch_op.drop_index("ix_interviews_user_id")
        batch_op.drop_constraint("fk_interviews_user_id", type_="foreignkey")
        batch_op.drop_column("user_id")

    with op.batch_alter_table("candidates") as batch_op:
        batch_op.drop_index("ix_candidates_user_id")
        batch_op.drop_constraint("fk_candidates_user_id", type_="foreignkey")
        batch_op.drop_column("user_id")

    op.drop_index("ix_users_email", table_name="users")
    op.drop_table("users")
