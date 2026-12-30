"""Repository for routing_logs CRUD operations."""

from __future__ import annotations

from typing import List, Optional

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from src.models.routing import RoutingLog
from src.schemas.database import RoutingLogCreate


class RoutingRepository:
    def __init__(self, session: Session):
        self.session = session

    def create(self, payload: RoutingLogCreate) -> RoutingLog:
        record = RoutingLog(
            source_location=payload.source_location,
            destination_shelf=payload.destination_shelf,
            waypoints=list(payload.waypoints),
            route_distance=payload.route_distance,
            route_status=payload.route_status,
        )
        self.session.add(record)
        self.session.flush()
        self.session.refresh(record)
        return record

    def list_routes(
        self,
        destination_shelf: Optional[str] = None,
        route_status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[RoutingLog]:
        stmt = select(RoutingLog).order_by(desc(RoutingLog.created_at))
        if destination_shelf:
            stmt = stmt.where(RoutingLog.destination_shelf == destination_shelf)
        if route_status:
            stmt = stmt.where(RoutingLog.route_status == route_status)
        stmt = stmt.limit(max(1, min(limit, 500))).offset(max(0, offset))
        return list(self.session.execute(stmt).scalars().all())

    def delete(self, route_id: int) -> bool:
        record = self.session.get(RoutingLog, route_id)
        if not record:
            return False
        self.session.delete(record)
        self.session.flush()
        return True

    def count(self) -> int:
        return int(self.session.execute(select(func.count(RoutingLog.id))).scalar_one())
