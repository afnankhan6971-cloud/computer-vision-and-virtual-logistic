"""Repository for detection_logs CRUD operations."""

from __future__ import annotations

from typing import List, Optional

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from src.models.detection import DetectionLog
from src.schemas.database import DetectionLogCreate


class DetectionRepository:
    def __init__(self, session: Session):
        self.session = session

    def create(self, payload: DetectionLogCreate) -> DetectionLog:
        record = DetectionLog(
            object_class=payload.object_class,
            confidence=payload.confidence,
            bounding_box=list(payload.bounding_box),
            model_name=payload.model_name,
        )
        self.session.add(record)
        self.session.flush()
        self.session.refresh(record)
        return record

    def list_detections(
        self,
        object_class: Optional[str] = None,
        min_confidence: Optional[float] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[DetectionLog]:
        stmt = select(DetectionLog).order_by(desc(DetectionLog.created_at))
        if object_class:
            stmt = stmt.where(DetectionLog.object_class == object_class)
        if min_confidence is not None:
            stmt = stmt.where(DetectionLog.confidence >= min_confidence)
        stmt = stmt.limit(max(1, min(limit, 500))).offset(max(0, offset))
        return list(self.session.execute(stmt).scalars().all())

    def delete(self, detection_id: int) -> bool:
        record = self.session.get(DetectionLog, detection_id)
        if not record:
            return False
        self.session.delete(record)
        self.session.flush()
        return True

    def count(self) -> int:
        return int(self.session.execute(select(func.count(DetectionLog.id))).scalar_one())
