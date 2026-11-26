"""SQLAlchemy 2.0 ORM models for prediction persistence."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    Index,
    Integer,
    JSON,
    String,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class PredictionRecord(Base):
    """Database model persisting customer churn predictions and explanations."""

    __tablename__ = "prediction_records"

    # UUID primary key generated at application level for deterministic tracking
    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        nullable=False,
    )

    # Optional customer identifier for traceability; indexed for fast history queries
    customer_id: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        index=True,
    )

    # Model inference results
    churn_probability: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    decision_threshold: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    # Constrained to binary 0 or 1
    churn_prediction: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    risk_tier: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    model_version: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="1.0.0",
    )

    # Portable JSON type: JSONB on PostgreSQL, standard JSON on SQLite
    explanation: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSON().with_variant(JSONB, "postgresql"),
        nullable=True,
    )

    # Request ID correlating prediction with API access logs
    request_id: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        index=True,
    )

    # Timezone-aware creation timestamp (UTC)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )

    __table_args__ = (
        CheckConstraint(
            "churn_prediction IN (0, 1)",
            name="ck_prediction_records_churn_prediction_binary",
        ),
        # Composite index optimizing customer history lookups sorted by timestamp
        Index(
            "ix_prediction_records_customer_created_at",
            "customer_id",
            "created_at",
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<PredictionRecord(id={self.id}, customer_id={self.customer_id}, "
            f"prob={self.churn_probability:.4f}, pred={self.churn_prediction})>"
        )
