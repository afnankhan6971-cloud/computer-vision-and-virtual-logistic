"""ORM model for mistake_predictions."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import CheckConstraint, DateTime, Float, Index, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from src.models.base import Base


class MistakePrediction(Base):
    __tablename__ = "mistake_predictions"
    __table_args__ = (
        CheckConstraint(
            "risk_level IN ('low', 'medium', 'high', 'critical')",
            name="ck_mistake_predictions_risk_level",
        ),
        CheckConstraint(
            "confidence >= 0.0 AND confidence <= 1.0",
            name="ck_mistake_predictions_confidence_range",
        ),
        CheckConstraint(
            "prediction_status IN ('active', 'acknowledged', 'resolved', 'false_positive')",
            name="ck_mistake_predictions_status",
        ),
        Index("ix_mistake_predictions_risk_created", "risk_level", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    predicted_item: Mapped[str] = mapped_column(String(128), nullable=False)
    expected_item: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    risk_level: Mapped[str] = mapped_column(String(24), nullable=False, default="low", index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    prediction_status: Mapped[str] = mapped_column(String(32), nullable=False, default="active", index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )
