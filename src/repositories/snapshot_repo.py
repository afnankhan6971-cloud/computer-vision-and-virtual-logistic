"""Repository for snapshots metadata CRUD operations."""

from __future__ import annotations

from typing import List, Optional

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from src.models.snapshot import Snapshot
from src.schemas.database import SnapshotCreate


class SnapshotRepository:
    def __init__(self, session: Session):
        self.session = session

    def create(self, payload: SnapshotCreate) -> Snapshot:
        record = Snapshot(
            filename=payload.filename,
            file_path=payload.file_path,
            snapshot_metadata=dict(payload.snapshot_metadata),
        )
        self.session.add(record)
        self.session.flush()
        self.session.refresh(record)
        return record

    def get_by_filename(self, filename: str) -> Optional[Snapshot]:
        stmt = select(Snapshot).where(Snapshot.filename == filename)
        return self.session.execute(stmt).scalar_one_or_none()

    def list_snapshots(self, limit: int = 100, offset: int = 0) -> List[Snapshot]:
        stmt = (
            select(Snapshot)
            .order_by(desc(Snapshot.created_at))
            .limit(max(1, min(limit, 500)))
            .offset(max(0, offset))
        )
        return list(self.session.execute(stmt).scalars().all())

    def delete(self, snapshot_id: int) -> bool:
        record = self.session.get(Snapshot, snapshot_id)
        if not record:
            return False
        self.session.delete(record)
        self.session.flush()
        return True

    def count(self) -> int:
        return int(self.session.execute(select(func.count(Snapshot.id))).scalar_one())
