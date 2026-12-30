"""FastAPI Router for Supabase health, stats, history, and CRUD APIs.

Automatically uses:
- Supabase HTTPS REST API (`SUPABASE_URL` + `SUPABASE_ANON_KEY`) when configured
- Direct SQLAlchemy + Psycopg 3 (`DATABASE_URL`) when configured
Returns explicit 503/unconfigured responses if neither is configured (never SQLite).
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from src import database
from src.repositories import (
    DetectionRepository,
    MistakePredictionRepository,
    PackingRepository,
    RoutingRepository,
    SnapshotRepository,
    WarehouseRepository,
)
from src.schemas import (
    DatabaseHealthResponse,
    DatabaseStatsResponse,
    DetectionLogRead,
    InventoryItemCreate,
    InventoryItemRead,
    InventoryItemUpdate,
    MistakePredictionCreate,
    MistakePredictionRead,
    PackingEventCreate,
    PackingEventRead,
    PackingOrderCreate,
    PackingOrderRead,
    PackingOrderUpdate,
    RoutingLogCreate,
    RoutingLogRead,
    SnapshotRead,
    WarehouseShelfRead,
)
from src.services.db_persistence import active_backend_mode, db_persistence
from src.supabase_client import SupabaseAPIError, supabase_client

logger = logging.getLogger("visionlogix.api.database")

router = APIRouter(prefix="/api/database", tags=["Database"])


def _require_session(db: Optional[Session]) -> Session:
    if db is None:
        status = database.get_db_status()
        detail = status.get("last_error") or "Supabase database is not configured or unavailable."
        raise HTTPException(status_code=503, detail=detail)
    return db


def _handle_db_exception(exc: Exception) -> None:
    if isinstance(exc, SupabaseAPIError):
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
    if isinstance(exc, IntegrityError):
        raise HTTPException(status_code=409, detail="Database constraint conflict (duplicate or invalid reference).")
    if isinstance(exc, SQLAlchemyError):
        logger.warning("Database query failed: %s", exc)
        raise HTTPException(status_code=503, detail="Database temporarily unavailable. Check Supabase connection.")
    raise exc


# -----------------------------------------------------------------------------
# Health & Stats
# -----------------------------------------------------------------------------

@router.get("/health", response_model=DatabaseHealthResponse)
def database_health(refresh: bool = Query(True, description="Run live connection check")):
    """Report sanitized Supabase connection health (REST or PostgreSQL)."""
    mode = active_backend_mode()
    if mode == "supabase_rest":
        info = supabase_client.check_connection(verify_tables=True) if refresh else supabase_client.get_status()
    else:
        info = database.check_connection(update_status=True) if refresh else database.get_db_status()

    if not info.get("configured"):
        state = "unconfigured"
    elif info.get("connected"):
        state = "connected"
    else:
        state = "disconnected"

    return DatabaseHealthResponse(
        status=state,
        connected=bool(info.get("connected")),
        configured=bool(info.get("configured")),
        provider=info.get("provider", "Supabase"),
        app_env=info.get("app_env", "development"),
        tables_initialized=bool(info.get("tables_initialized")),
        last_connected_at=info.get("last_connected_at"),
        last_checked_at=info.get("last_checked_at"),
        last_error=info.get("last_error"),
        host_hint=info.get("host_hint"),
    )


@router.get("/stats", response_model=DatabaseStatsResponse)
def database_stats():
    """Return row counts for all 8 VisionLogix tables."""
    return DatabaseStatsResponse(**db_persistence.get_database_stats())


# -----------------------------------------------------------------------------
# Packing Orders & Events
# -----------------------------------------------------------------------------

@router.get("/packing-orders", response_model=List[PackingOrderRead])
def list_packing_orders(
    status: Optional[str] = Query(None, description="Filter by order status"),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Optional[Session] = Depends(database.get_db),
):
    try:
        if active_backend_mode() == "supabase_rest":
            filters = {"status": f"eq.{status}"} if status else None
            return supabase_client.list_rows("packing_orders", filters=filters, limit=limit, offset=offset)
        session = _require_session(db)
        return PackingRepository(session).list_orders(status=status, limit=limit, offset=offset)
    except HTTPException:
        raise
    except Exception as exc:
        _handle_db_exception(exc)


@router.post("/packing-orders", response_model=PackingOrderRead, status_code=201)
def create_packing_order(payload: PackingOrderCreate, db: Optional[Session] = Depends(database.get_db)):
    try:
        if active_backend_mode() == "supabase_rest":
            body = payload.model_dump()
            if body.get("status") == "completed":
                body["completed_at"] = datetime.now(timezone.utc).isoformat()
            return supabase_client.insert_row("packing_orders", body)
        session = _require_session(db)
        order = PackingRepository(session).create_order(payload)
        session.commit()
        return order
    except HTTPException:
        raise
    except Exception as exc:
        if db is not None:
            db.rollback()
        _handle_db_exception(exc)


@router.patch("/packing-orders/{order_id}", response_model=PackingOrderRead)
def update_packing_order(
    order_id: int,
    payload: PackingOrderUpdate,
    db: Optional[Session] = Depends(database.get_db),
):
    try:
        if active_backend_mode() == "supabase_rest":
            body = payload.model_dump(exclude_none=True, mode="json")
            if body.get("status") == "completed" and "completed_at" not in body:
                body["completed_at"] = datetime.now(timezone.utc).isoformat()
            rows = supabase_client.update_rows("packing_orders", {"id": f"eq.{order_id}"}, body)
            if not rows:
                raise HTTPException(status_code=404, detail=f"Packing order {order_id} not found.")
            return rows[0]
        session = _require_session(db)
        order = PackingRepository(session).update_order(order_id, payload)
        if not order:
            raise HTTPException(status_code=404, detail=f"Packing order {order_id} not found.")
        session.commit()
        return order
    except HTTPException:
        raise
    except Exception as exc:
        if db is not None:
            db.rollback()
        _handle_db_exception(exc)


@router.get("/packing-events", response_model=List[PackingEventRead])
def list_packing_events(
    order_id: Optional[int] = Query(None, gt=0),
    event_type: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Optional[Session] = Depends(database.get_db),
):
    try:
        if active_backend_mode() == "supabase_rest":
            filters: Dict[str, str] = {}
            if order_id is not None:
                filters["order_id"] = f"eq.{order_id}"
            if event_type:
                filters["event_type"] = f"eq.{event_type}"
            return supabase_client.list_rows("packing_events", filters=filters or None, limit=limit, offset=offset)
        session = _require_session(db)
        return PackingRepository(session).list_events(
            order_id=order_id, event_type=event_type, limit=limit, offset=offset
        )
    except HTTPException:
        raise
    except Exception as exc:
        _handle_db_exception(exc)


@router.post("/packing-events", response_model=PackingEventRead, status_code=201)
def create_packing_event(payload: PackingEventCreate, db: Optional[Session] = Depends(database.get_db)):
    try:
        if active_backend_mode() == "supabase_rest":
            existing = supabase_client.list_rows(
                "packing_orders", filters={"id": f"eq.{payload.order_id}"}, limit=1
            )
            if not existing:
                raise HTTPException(status_code=404, detail=f"Packing order {payload.order_id} not found.")
            return supabase_client.insert_row("packing_events", payload.model_dump())
        session = _require_session(db)
        repo = PackingRepository(session)
        if repo.get_order_by_id(payload.order_id) is None:
            raise HTTPException(status_code=404, detail=f"Packing order {payload.order_id} not found.")
        event = repo.create_event(payload)
        session.commit()
        return event
    except HTTPException:
        raise
    except Exception as exc:
        if db is not None:
            db.rollback()
        _handle_db_exception(exc)


# -----------------------------------------------------------------------------
# Detection Logs
# -----------------------------------------------------------------------------

@router.get("/detections", response_model=List[DetectionLogRead])
def list_detections(
    object_class: Optional[str] = Query(None),
    min_confidence: Optional[float] = Query(None, ge=0.0, le=1.0),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Optional[Session] = Depends(database.get_db),
):
    try:
        if active_backend_mode() == "supabase_rest":
            filters: Dict[str, str] = {}
            if object_class:
                filters["object_class"] = f"eq.{object_class}"
            if min_confidence is not None:
                filters["confidence"] = f"gte.{min_confidence}"
            return supabase_client.list_rows("detection_logs", filters=filters or None, limit=limit, offset=offset)
        session = _require_session(db)
        return DetectionRepository(session).list_detections(
            object_class=object_class,
            min_confidence=min_confidence,
            limit=limit,
            offset=offset,
        )
    except HTTPException:
        raise
    except Exception as exc:
        _handle_db_exception(exc)


# -----------------------------------------------------------------------------
# Inventory & Shelves
# -----------------------------------------------------------------------------

@router.get("/inventory", response_model=List[InventoryItemRead])
def list_inventory(
    item_class: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    shelf_id: Optional[int] = Query(None, gt=0),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Optional[Session] = Depends(database.get_db),
):
    try:
        if active_backend_mode() == "supabase_rest":
            filters: Dict[str, str] = {}
            if item_class:
                filters["item_class"] = f"eq.{item_class}"
            if status:
                filters["status"] = f"eq.{status}"
            if shelf_id is not None:
                filters["shelf_id"] = f"eq.{shelf_id}"
            return supabase_client.list_rows("inventory_items", filters=filters or None, limit=limit, offset=offset)
        session = _require_session(db)
        return WarehouseRepository(session).list_items(
            item_class=item_class, status=status, shelf_id=shelf_id, limit=limit, offset=offset
        )
    except HTTPException:
        raise
    except Exception as exc:
        _handle_db_exception(exc)


@router.get("/shelves", response_model=List[WarehouseShelfRead])
def list_shelves(db: Optional[Session] = Depends(database.get_db)):
    try:
        if active_backend_mode() == "supabase_rest":
            return supabase_client.list_rows("warehouse_shelves", order_by="shelf_code", desc=False, limit=200)
        session = _require_session(db)
        return WarehouseRepository(session).list_shelves()
    except HTTPException:
        raise
    except Exception as exc:
        _handle_db_exception(exc)


@router.post("/inventory", response_model=InventoryItemRead, status_code=201)
def create_inventory_item(payload: InventoryItemCreate, db: Optional[Session] = Depends(database.get_db)):
    try:
        if active_backend_mode() == "supabase_rest":
            return supabase_client.insert_row("inventory_items", payload.model_dump())
        session = _require_session(db)
        item = WarehouseRepository(session).create_item(payload)
        session.commit()
        return item
    except HTTPException:
        raise
    except Exception as exc:
        if db is not None:
            db.rollback()
        _handle_db_exception(exc)


@router.patch("/inventory/{item_id}", response_model=InventoryItemRead)
def update_inventory_item(
    item_id: int,
    payload: InventoryItemUpdate,
    db: Optional[Session] = Depends(database.get_db),
):
    try:
        if active_backend_mode() == "supabase_rest":
            rows = supabase_client.update_rows(
                "inventory_items",
                {"id": f"eq.{item_id}"},
                payload.model_dump(exclude_none=True),
            )
            if not rows:
                raise HTTPException(status_code=404, detail=f"Inventory item {item_id} not found.")
            return rows[0]
        session = _require_session(db)
        item = WarehouseRepository(session).update_item(item_id, payload)
        if not item:
            raise HTTPException(status_code=404, detail=f"Inventory item {item_id} not found.")
        session.commit()
        return item
    except HTTPException:
        raise
    except Exception as exc:
        if db is not None:
            db.rollback()
        _handle_db_exception(exc)


@router.delete("/inventory/{item_id}")
def delete_inventory_item(item_id: int, db: Optional[Session] = Depends(database.get_db)):
    try:
        if active_backend_mode() == "supabase_rest":
            rows = supabase_client.delete_rows("inventory_items", {"id": f"eq.{item_id}"})
            if not rows:
                raise HTTPException(status_code=404, detail=f"Inventory item {item_id} not found.")
            return {"success": True, "deleted_id": item_id}
        session = _require_session(db)
        deleted = WarehouseRepository(session).delete_item(item_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Inventory item {item_id} not found.")
        session.commit()
        return {"success": True, "deleted_id": item_id}
    except HTTPException:
        raise
    except Exception as exc:
        if db is not None:
            db.rollback()
        _handle_db_exception(exc)


# -----------------------------------------------------------------------------
# Routing History
# -----------------------------------------------------------------------------

@router.get("/routing-history", response_model=List[RoutingLogRead])
def list_routing_history(
    destination_shelf: Optional[str] = Query(None),
    route_status: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Optional[Session] = Depends(database.get_db),
):
    try:
        if active_backend_mode() == "supabase_rest":
            filters: Dict[str, str] = {}
            if destination_shelf:
                filters["destination_shelf"] = f"eq.{destination_shelf}"
            if route_status:
                filters["route_status"] = f"eq.{route_status}"
            return supabase_client.list_rows("routing_logs", filters=filters or None, limit=limit, offset=offset)
        session = _require_session(db)
        return RoutingRepository(session).list_routes(
            destination_shelf=destination_shelf,
            route_status=route_status,
            limit=limit,
            offset=offset,
        )
    except HTTPException:
        raise
    except Exception as exc:
        _handle_db_exception(exc)


@router.post("/routing-history", response_model=RoutingLogRead, status_code=201)
def create_routing_log(payload: RoutingLogCreate, db: Optional[Session] = Depends(database.get_db)):
    try:
        if active_backend_mode() == "supabase_rest":
            return supabase_client.insert_row("routing_logs", payload.model_dump())
        session = _require_session(db)
        route = RoutingRepository(session).create(payload)
        session.commit()
        return route
    except HTTPException:
        raise
    except Exception as exc:
        if db is not None:
            db.rollback()
        _handle_db_exception(exc)


# -----------------------------------------------------------------------------
# Mistake Predictions
# -----------------------------------------------------------------------------

@router.get("/mistake-predictions", response_model=List[MistakePredictionRead])
def list_mistake_predictions(
    risk_level: Optional[str] = Query(None),
    prediction_status: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Optional[Session] = Depends(database.get_db),
):
    try:
        if active_backend_mode() == "supabase_rest":
            filters: Dict[str, str] = {}
            if risk_level:
                filters["risk_level"] = f"eq.{risk_level}"
            if prediction_status:
                filters["prediction_status"] = f"eq.{prediction_status}"
            return supabase_client.list_rows("mistake_predictions", filters=filters or None, limit=limit, offset=offset)
        session = _require_session(db)
        return MistakePredictionRepository(session).list_predictions(
            risk_level=risk_level,
            prediction_status=prediction_status,
            limit=limit,
            offset=offset,
        )
    except HTTPException:
        raise
    except Exception as exc:
        _handle_db_exception(exc)


@router.post("/mistake-predictions", response_model=MistakePredictionRead, status_code=201)
def create_mistake_prediction(
    payload: MistakePredictionCreate,
    db: Optional[Session] = Depends(database.get_db),
):
    try:
        if active_backend_mode() == "supabase_rest":
            return supabase_client.insert_row("mistake_predictions", payload.model_dump())
        session = _require_session(db)
        pred = MistakePredictionRepository(session).create(payload)
        session.commit()
        return pred
    except HTTPException:
        raise
    except Exception as exc:
        if db is not None:
            db.rollback()
        _handle_db_exception(exc)


# -----------------------------------------------------------------------------
# Snapshots History
# -----------------------------------------------------------------------------

@router.get("/snapshots", response_model=List[SnapshotRead])
def list_snapshot_records(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Optional[Session] = Depends(database.get_db),
):
    try:
        if active_backend_mode() == "supabase_rest":
            rows = supabase_client.list_rows("snapshots", limit=limit, offset=offset)
            # Map `metadata` key into schema cleanly (SnapshotRead uses validation_alias='snapshot_metadata')
            return [
                {
                    "id": r["id"],
                    "filename": r["filename"],
                    "file_path": r["file_path"],
                    "snapshot_metadata": r.get("metadata") or {},
                    "created_at": r["created_at"],
                }
                for r in rows
            ]
        session = _require_session(db)
        return SnapshotRepository(session).list_snapshots(limit=limit, offset=offset)
    except HTTPException:
        raise
    except Exception as exc:
        _handle_db_exception(exc)
