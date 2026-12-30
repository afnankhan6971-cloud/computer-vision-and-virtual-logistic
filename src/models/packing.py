"""ORM models for packing_orders and packing_events."""

from __future__ import annotations

from datetime import datetime
from typing import Any, List, Optional

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.models.base import Base


class PackingOrder(Base):
    __tablename__ = "packing_orders"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'in_progress', 'completed', 'cancelled', 'failed')",
            name="ck_packing_orders_status",
        ),
        Index("ix_packing_orders_status_created", "status", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    order_name: Mapped[str] = mapped_column(String(255), nullable=False)
    expected_items: Mapped[List[Any]] = mapped_column(JSONB, nullable=False, default=list)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    events: Mapped[List["PackingEvent"]] = relationship(
        "PackingEvent",
        back_populates="order",
        cascade="all, delete-orphan",
        lazy="selectin",
    )


class PackingEvent(Base):
    __tablename__ = "packing_events"
    __table_args__ = (
        CheckConstraint(
            "event_type IN ('correct', 'incorrect', 'unexpected', 'missing', 'skipped', 'completed')",
            name="ck_packing_events_type",
        ),
        CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="ck_packing_events_confidence_range",
        ),
        Index("ix_packing_events_order_created", "order_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("packing_orders.id", ondelete="CASCADE"), nullable=False, index=True
    )
    detected_item: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    expected_item: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    event_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )

    order: Mapped[PackingOrder] = relationship("PackingOrder", back_populates="events")
