"""Repository for packing_orders and packing_events CRUD operations."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from src.models.packing import PackingEvent, PackingOrder
from src.schemas.database import PackingEventCreate, PackingOrderCreate, PackingOrderUpdate


class PackingRepository:
    def __init__(self, session: Session):
        self.session = session

    # --- Orders ---

    def create_order(self, payload: PackingOrderCreate) -> PackingOrder:
        completed_at = datetime.now(timezone.utc) if payload.status == "completed" else None
        order = PackingOrder(
            order_code=payload.order_code,
            order_name=payload.order_name,
            expected_items=list(payload.expected_items),
            status=payload.status,
            completed_at=completed_at,
        )
        self.session.add(order)
        self.session.flush()
        self.session.refresh(order)
        return order

    def get_order_by_id(self, order_id: int) -> Optional[PackingOrder]:
        return self.session.get(PackingOrder, order_id)

    def get_order_by_code(self, order_code: str) -> Optional[PackingOrder]:
        stmt = select(PackingOrder).where(PackingOrder.order_code == order_code)
        return self.session.execute(stmt).scalar_one_or_none()

    def list_orders(
        self,
        status: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[PackingOrder]:
        stmt = select(PackingOrder).order_by(desc(PackingOrder.created_at))
        if status:
            stmt = stmt.where(PackingOrder.status == status)
        stmt = stmt.limit(max(1, min(limit, 500))).offset(max(0, offset))
        return list(self.session.execute(stmt).scalars().all())

    def update_order(self, order_id: int, payload: PackingOrderUpdate) -> Optional[PackingOrder]:
        order = self.get_order_by_id(order_id)
        if not order:
            return None
        if payload.order_name is not None:
            order.order_name = payload.order_name
        if payload.expected_items is not None:
            order.expected_items = list(payload.expected_items)
        if payload.status is not None:
            order.status = payload.status
            if payload.status == "completed" and order.completed_at is None:
                order.completed_at = payload.completed_at or datetime.now(timezone.utc)
        if payload.completed_at is not None:
            order.completed_at = payload.completed_at
        self.session.flush()
        self.session.refresh(order)
        return order

    def delete_order(self, order_id: int) -> bool:
        order = self.get_order_by_id(order_id)
        if not order:
            return False
        self.session.delete(order)
        self.session.flush()
        return True

    def count_orders(self) -> int:
        return int(self.session.execute(select(func.count(PackingOrder.id))).scalar_one())

    # --- Events ---

    def create_event(self, payload: PackingEventCreate) -> PackingEvent:
        event = PackingEvent(
            order_id=payload.order_id,
            detected_item=payload.detected_item,
            expected_item=payload.expected_item,
            event_type=payload.event_type,
            confidence=payload.confidence,
        )
        self.session.add(event)
        self.session.flush()
        self.session.refresh(event)
        return event

    def list_events(
        self,
        order_id: Optional[int] = None,
        event_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[PackingEvent]:
        stmt = select(PackingEvent).order_by(desc(PackingEvent.created_at))
        if order_id is not None:
            stmt = stmt.where(PackingEvent.order_id == order_id)
        if event_type:
            stmt = stmt.where(PackingEvent.event_type == event_type)
        stmt = stmt.limit(max(1, min(limit, 500))).offset(max(0, offset))
        return list(self.session.execute(stmt).scalars().all())

    def count_events(self) -> int:
        return int(self.session.execute(select(func.count(PackingEvent.id))).scalar_one())
