"""Initial migration creating prediction_records table.

Revision ID: 001
Revises: 
Create Date: 2026-11-17 22:40:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "prediction_records",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("customer_id", sa.String(length=64), nullable=True),
        sa.Column("churn_probability", sa.Float(), nullable=False),
        sa.Column("decision_threshold", sa.Float(), nullable=False),
        sa.Column("churn_prediction", sa.Integer(), nullable=False),
        sa.Column("risk_tier", sa.String(length=64), nullable=False),
        sa.Column("model_version", sa.String(length=32), nullable=False, server_default="1.0.0"),
        sa.Column(
            "explanation",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column("request_id", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
        ),
        sa.CheckConstraint(
            "churn_prediction IN (0, 1)",
            name="ck_prediction_records_churn_prediction_binary",
        ),
    )
    op.create_index(
        "ix_prediction_records_customer_id",
        "prediction_records",
        ["customer_id"],
        unique=False,
    )
    op.create_index(
        "ix_prediction_records_request_id",
        "prediction_records",
        ["request_id"],
        unique=False,
    )
    op.create_index(
        "ix_prediction_records_created_at",
        "prediction_records",
        ["created_at"],
        unique=False,
    )
    op.create_index(
        "ix_prediction_records_customer_created_at",
        "prediction_records",
        ["customer_id", "created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_prediction_records_customer_created_at", table_name="prediction_records")
    op.drop_index("ix_prediction_records_created_at", table_name="prediction_records")
    op.drop_index("ix_prediction_records_request_id", table_name="prediction_records")
    op.drop_index("ix_prediction_records_customer_id", table_name="prediction_records")
    op.drop_table("prediction_records")
