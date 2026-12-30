"""ORM models for warehouse_shelves and inventory_items."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from sqlalchemy import CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.models.base import Base


class WarehouseShelf(Base):
    __tablename__ = "warehouse_shelves"
    __table_args__ = (
        CheckConstraint("capacity >= 0.0", name="ck_warehouse_shelves_capacity_nonneg"),
        CheckConstraint("occupied_volume >= 0.0", name="ck_warehouse_shelves_occupied_nonneg"),
        CheckConstraint(
            "status IN ('available', 'occupied', 'reserved', 'full', 'maintenance')",
            name="ck_warehouse_shelves_status",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    shelf_code: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    position_x: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    position_y: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    position_z: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    capacity: Mapped[float] = mapped_column(Float, nullable=False, default=100.0)
    occupied_volume: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="available", index=True)

    items: Mapped[List["InventoryItem"]] = relationship(
        "InventoryItem",
        back_populates="shelf",
        lazy="selectin",
    )


class InventoryItem(Base):
    __tablename__ = "inventory_items"
    __table_args__ = (
        CheckConstraint("quantity >= 0", name="ck_inventory_items_quantity_nonneg"),
        CheckConstraint(
            "status IN ('in_stock', 'reserved', 'allocated', 'packed', 'out_of_stock', 'demo')",
            name="ck_inventory_items_status",
        ),
        Index("ix_inventory_items_shelf_status", "shelf_id", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    item_name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    item_class: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    shelf_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("warehouse_shelves.id", ondelete="SET NULL"), nullable=True, index=True
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="in_stock", index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )

    shelf: Mapped[Optional[WarehouseShelf]] = relationship("WarehouseShelf", back_populates="items")
