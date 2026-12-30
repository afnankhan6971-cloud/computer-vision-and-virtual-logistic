"""ORM model for routing_logs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, List

from sqlalchemy import CheckConstraint, DateTime, Float, Index, Integer, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.models.base import Base


class RoutingLog(Base):
    __tablename__ = "routing_logs"
    __table_args__ = (
        CheckConstraint("route_distance >= 0.0", name="ck_routing_logs_distance_nonneg"),
        CheckConstraint(
            "route_status IN ('computed', 'in_progress', 'completed', 'blocked', 'failed')",
            name="ck_routing_logs_status",
        ),
        Index("ix_routing_logs_dest_created", "destination_shelf", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_location: Mapped[str] = mapped_column(String(128), nullable=False)
    destination_shelf: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    waypoints: Mapped[List[Any]] = mapped_column(JSONB, nullable=False, default=list)
    route_distance: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    route_status: Mapped[str] = mapped_column(String(32), nullable=False, default="computed", index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )
