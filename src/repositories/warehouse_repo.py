"""Repository for warehouse_shelves and inventory_items CRUD operations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from src.models.warehouse import InventoryItem, WarehouseShelf
from src.schemas.database import InventoryItemCreate, InventoryItemUpdate, WarehouseShelfCreate


class WarehouseRepository:
    def __init__(self, session: Session):
        self.session = session

    # --- Shelves ---

    def ensure_shelves_exist(self, shelves: List[Dict[str, Any]]) -> int:
        created = 0
        for data in shelves:
            code = data["shelf_code"]
            if self.get_shelf_by_code(code) is None:
                shelf = WarehouseShelf(
                    shelf_code=code,
                    position_x=float(data.get("position_x", 0.0)),
                    position_y=float(data.get("position_y", 0.0)),
                    position_z=float(data.get("position_z", 0.0)),
                    capacity=float(data.get("capacity", 100.0)),
                    occupied_volume=float(data.get("occupied_volume", 0.0)),
                    status=str(data.get("status", "available")),
                )
                self.session.add(shelf)
                created += 1
        if created:
            self.session.flush()
        return created

    def create_shelf(self, payload: WarehouseShelfCreate) -> WarehouseShelf:
        shelf = WarehouseShelf(
            shelf_code=payload.shelf_code,
            position_x=payload.position_x,
            position_y=payload.position_y,
            position_z=payload.position_z,
            capacity=payload.capacity,
            occupied_volume=payload.occupied_volume,
            status=payload.status,
        )
        self.session.add(shelf)
        self.session.flush()
        self.session.refresh(shelf)
        return shelf

    def get_shelf_by_code(self, shelf_code: str) -> Optional[WarehouseShelf]:
        stmt = select(WarehouseShelf).where(WarehouseShelf.shelf_code == shelf_code)
        return self.session.execute(stmt).scalar_one_or_none()

    def get_shelf_by_id(self, shelf_id: int) -> Optional[WarehouseShelf]:
        return self.session.get(WarehouseShelf, shelf_id)

    def list_shelves(self) -> List[WarehouseShelf]:
        stmt = select(WarehouseShelf).order_by(WarehouseShelf.shelf_code.asc())
        return list(self.session.execute(stmt).scalars().all())

    def update_shelf_allocation(
        self,
        shelf_code: str,
        occupied_volume: Optional[float] = None,
        status: Optional[str] = None,
    ) -> Optional[WarehouseShelf]:
        shelf = self.get_shelf_by_code(shelf_code)
        if not shelf:
            return None
        if occupied_volume is not None:
            shelf.occupied_volume = max(0.0, float(occupied_volume))
        if status is not None:
            shelf.status = status
        self.session.flush()
        self.session.refresh(shelf)
        return shelf

    def count_shelves(self) -> int:
        return int(self.session.execute(select(func.count(WarehouseShelf.id))).scalar_one())

    # --- Inventory Items ---

    def create_item(self, payload: InventoryItemCreate) -> InventoryItem:
        item = InventoryItem(
            item_name=payload.item_name,
            item_class=payload.item_class,
            quantity=payload.quantity,
            shelf_id=payload.shelf_id,
            status=payload.status,
        )
        self.session.add(item)
        self.session.flush()
        self.session.refresh(item)
        return item

    def get_item_by_id(self, item_id: int) -> Optional[InventoryItem]:
        return self.session.get(InventoryItem, item_id)

    def list_items(
        self,
        item_class: Optional[str] = None,
        status: Optional[str] = None,
        shelf_id: Optional[int] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[InventoryItem]:
        stmt = select(InventoryItem).order_by(desc(InventoryItem.created_at))
        if item_class:
            stmt = stmt.where(InventoryItem.item_class == item_class)
        if status:
            stmt = stmt.where(InventoryItem.status == status)
        if shelf_id is not None:
            stmt = stmt.where(InventoryItem.shelf_id == shelf_id)
        stmt = stmt.limit(max(1, min(limit, 500))).offset(max(0, offset))
        return list(self.session.execute(stmt).scalars().all())

    def update_item(self, item_id: int, payload: InventoryItemUpdate) -> Optional[InventoryItem]:
        item = self.get_item_by_id(item_id)
        if not item:
            return None
        if payload.item_name is not None:
            item.item_name = payload.item_name
        if payload.item_class is not None:
            item.item_class = payload.item_class
        if payload.quantity is not None:
            item.quantity = payload.quantity
        if payload.shelf_id is not None:
            item.shelf_id = payload.shelf_id
        if payload.status is not None:
            item.status = payload.status
        self.session.flush()
        self.session.refresh(item)
        return item

    def delete_item(self, item_id: int) -> bool:
        item = self.get_item_by_id(item_id)
        if not item:
            return False
        self.session.delete(item)
        self.session.flush()
        return True

    def count_items(self) -> int:
        return int(self.session.execute(select(func.count(InventoryItem.id))).scalar_one())
