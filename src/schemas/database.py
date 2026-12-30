"""Pydantic v2 request and response schemas for VisionLogix database entities."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


# -----------------------------------------------------------------------------
# Health & Stats
# -----------------------------------------------------------------------------

class DatabaseHealthResponse(BaseModel):
    status: Literal["connected", "disconnected", "unconfigured"]
    connected: bool
    configured: bool
    provider: str = "Supabase PostgreSQL"
    app_env: str = "development"
    tables_initialized: bool = False
    last_connected_at: Optional[str] = None
    last_checked_at: Optional[str] = None
    last_error: Optional[str] = None
    host_hint: Optional[str] = None


class DatabaseStatsResponse(BaseModel):
    connected: bool
    provider: str = "Supabase PostgreSQL"
    packing_orders: int = 0
    packing_events: int = 0
    detection_logs: int = 0
    inventory_items: int = 0
    warehouse_shelves: int = 0
    routing_logs: int = 0
    mistake_predictions: int = 0
    snapshots: int = 0
    last_connected_at: Optional[str] = None
    last_error: Optional[str] = None


# -----------------------------------------------------------------------------
# Packing Orders & Events
# -----------------------------------------------------------------------------

PackingOrderStatus = Literal["pending", "in_progress", "completed", "cancelled", "failed"]
PackingEventType = Literal["correct", "incorrect", "unexpected", "missing", "skipped", "completed"]


class PackingOrderCreate(BaseModel):
    order_code: str = Field(..., min_length=1, max_length=64)
    order_name: str = Field(..., min_length=1, max_length=255)
    expected_items: List[str] = Field(default_factory=list)
    status: PackingOrderStatus = "pending"


class PackingOrderUpdate(BaseModel):
    order_name: Optional[str] = Field(None, min_length=1, max_length=255)
    expected_items: Optional[List[str]] = None
    status: Optional[PackingOrderStatus] = None
    completed_at: Optional[datetime] = None


class PackingOrderRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    order_code: str
    order_name: str
    expected_items: List[Any]
    status: str
    created_at: datetime
    completed_at: Optional[datetime] = None


class PackingEventCreate(BaseModel):
    order_id: int = Field(..., gt=0)
    detected_item: str = Field(..., min_length=1, max_length=128)
    expected_item: Optional[str] = Field(None, max_length=128)
    event_type: PackingEventType
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)


class PackingEventRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    order_id: int
    detected_item: str
    expected_item: Optional[str] = None
    event_type: str
    confidence: Optional[float] = None
    created_at: datetime


# -----------------------------------------------------------------------------
# Detection Logs
# -----------------------------------------------------------------------------

class DetectionLogCreate(BaseModel):
    object_class: str = Field(..., min_length=1, max_length=100)
    confidence: float = Field(..., ge=0.0, le=1.0)
    bounding_box: List[int] = Field(..., min_length=4, max_length=4)
    model_name: str = Field("yolov8n.pt", min_length=1, max_length=100)


class DetectionLogRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    object_class: str
    confidence: float
    bounding_box: List[int]
    model_name: str
    created_at: datetime


# -----------------------------------------------------------------------------
# Warehouse Shelves & Inventory
# -----------------------------------------------------------------------------

ShelfStatus = Literal["available", "occupied", "reserved", "full", "maintenance"]
InventoryStatus = Literal["in_stock", "reserved", "allocated", "packed", "out_of_stock", "demo"]


class WarehouseShelfCreate(BaseModel):
    shelf_code: str = Field(..., min_length=1, max_length=32)
    position_x: float = 0.0
    position_y: float = 0.0
    position_z: float = 0.0
    capacity: float = Field(100.0, ge=0.0)
    occupied_volume: float = Field(0.0, ge=0.0)
    status: ShelfStatus = "available"


class WarehouseShelfRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    shelf_code: str
    position_x: float
    position_y: float
    position_z: float
    capacity: float
    occupied_volume: float
    status: str


class InventoryItemCreate(BaseModel):
    item_name: str = Field(..., min_length=1, max_length=255)
    item_class: str = Field(..., min_length=1, max_length=100)
    quantity: int = Field(1, ge=0)
    shelf_id: Optional[int] = Field(None, gt=0)
    status: InventoryStatus = "in_stock"


class InventoryItemUpdate(BaseModel):
    item_name: Optional[str] = Field(None, min_length=1, max_length=255)
    item_class: Optional[str] = Field(None, min_length=1, max_length=100)
    quantity: Optional[int] = Field(None, ge=0)
    shelf_id: Optional[int] = Field(None, gt=0)
    status: Optional[InventoryStatus] = None


class InventoryItemRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    item_name: str
    item_class: str
    quantity: int
    shelf_id: Optional[int] = None
    status: str
    created_at: datetime


# -----------------------------------------------------------------------------
# Routing Logs
# -----------------------------------------------------------------------------

RouteStatus = Literal["computed", "in_progress", "completed", "blocked", "failed"]


class RoutingLogCreate(BaseModel):
    source_location: str = Field(..., min_length=1, max_length=128)
    destination_shelf: str = Field(..., min_length=1, max_length=64)
    waypoints: List[Any] = Field(default_factory=list)
    route_distance: float = Field(0.0, ge=0.0)
    route_status: RouteStatus = "computed"


class RoutingLogRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    source_location: str
    destination_shelf: str
    waypoints: List[Any]
    route_distance: float
    route_status: str
    created_at: datetime


# -----------------------------------------------------------------------------
# Mistake Predictions
# -----------------------------------------------------------------------------

RiskLevel = Literal["low", "medium", "high", "critical"]
PredictionStatus = Literal["active", "acknowledged", "resolved", "false_positive"]


class MistakePredictionCreate(BaseModel):
    predicted_item: str = Field(..., min_length=1, max_length=128)
    expected_item: Optional[str] = Field(None, max_length=128)
    risk_level: RiskLevel = "low"
    confidence: float = Field(..., ge=0.0, le=1.0)
    prediction_status: PredictionStatus = "active"


class MistakePredictionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    predicted_item: str
    expected_item: Optional[str] = None
    risk_level: str
    confidence: float
    prediction_status: str
    created_at: datetime


# -----------------------------------------------------------------------------
# Snapshots
# -----------------------------------------------------------------------------

class SnapshotCreate(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    filename: str = Field(..., min_length=1, max_length=255)
    file_path: str = Field(..., min_length=1, max_length=512)
    snapshot_metadata: Dict[str, Any] = Field(default_factory=dict, alias="metadata")


class SnapshotRead(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: int
    filename: str
    file_path: str
    metadata: Dict[str, Any] = Field(validation_alias="snapshot_metadata")
    created_at: datetime
