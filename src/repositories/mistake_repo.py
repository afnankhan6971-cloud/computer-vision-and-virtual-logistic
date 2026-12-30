"""Repository for mistake_predictions CRUD operations."""

from __future__ import annotations

from typing import List, Optional

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from src.models.mistake import MistakePrediction
from src.schemas.database import MistakePredictionCreate


class MistakePredictionRepository:
    def __init__(self, session: Session):
        self.session = session

    def create(self, payload: MistakePredictionCreate) -> MistakePrediction:
        record = MistakePrediction(
            predicted_item=payload.predicted_item,
            expected_item=payload.expected_item,
            risk_level=payload.risk_level,
            confidence=payload.confidence,
            prediction_status=payload.prediction_status,
        )
        self.session.add(record)
        self.session.flush()
        self.session.refresh(record)
        return record

    def list_predictions(
        self,
        risk_level: Optional[str] = None,
        prediction_status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[MistakePrediction]:
        stmt = select(MistakePrediction).order_by(desc(MistakePrediction.created_at))
        if risk_level:
            stmt = stmt.where(MistakePrediction.risk_level == risk_level)
        if prediction_status:
            stmt = stmt.where(MistakePrediction.prediction_status == prediction_status)
        stmt = stmt.limit(max(1, min(limit, 500))).offset(max(0, offset))
        return list(self.session.execute(stmt).scalars().all())

    def delete(self, prediction_id: int) -> bool:
        record = self.session.get(MistakePrediction, prediction_id)
        if not record:
            return False
        self.session.delete(record)
        self.session.flush()
        return True

    def count(self) -> int:
        return int(self.session.execute(select(func.count(MistakePrediction.id))).scalar_one())
