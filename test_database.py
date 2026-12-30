#!/usr/bin/env python3
"""Unit and Live Integration Tests for VisionLogix Supabase PostgreSQL integration.

Live Supabase tests run automatically when a real non-placeholder DATABASE_URL
is configured in `.env`. They create uniquely tagged records and delete only
their own test records in cleanup blocks (never touching production data).
"""

from __future__ import annotations

import os
import time
import uuid

import pytest
from fastapi.testclient import TestClient

from src import database
from src.api.app import app
from src.models import Base
from src.supabase_client import REQUIRED_TABLES, supabase_client
from src.repositories import (
    DetectionRepository,
    MistakePredictionRepository,
    PackingRepository,
    RoutingRepository,
    SnapshotRepository,
    WarehouseRepository,
)
from src.schemas import (
    DetectionLogCreate,
    InventoryItemCreate,
    InventoryItemUpdate,
    MistakePredictionCreate,
    PackingEventCreate,
    PackingOrderCreate,
    PackingOrderUpdate,
    RoutingLogCreate,
    SnapshotCreate,
)
from src.services.db_persistence import DatabasePersistenceService

EXPECTED_TABLES = {
    "packing_orders",
    "packing_events",
    "detection_logs",
    "inventory_items",
    "warehouse_shelves",
    "routing_logs",
    "mistake_predictions",
    "snapshots",
}


def test_all_eight_tables_registered():
    """Verify all 8 required PostgreSQL tables and key columns exist in ORM metadata."""
    actual = set(Base.metadata.tables.keys())
    missing = EXPECTED_TABLES - actual
    assert not missing, f"Missing SQLAlchemy tables: {missing}"

    assert "order_code" in Base.metadata.tables["packing_orders"].columns
    assert "order_id" in Base.metadata.tables["packing_events"].columns
    assert "bounding_box" in Base.metadata.tables["detection_logs"].columns
    assert "shelf_id" in Base.metadata.tables["inventory_items"].columns
    assert "shelf_code" in Base.metadata.tables["warehouse_shelves"].columns
    assert "waypoints" in Base.metadata.tables["routing_logs"].columns
    assert "risk_level" in Base.metadata.tables["mistake_predictions"].columns
    assert "metadata" in Base.metadata.tables["snapshots"].columns


def test_sqlite_rejected():
    """Verify SQLite URLs are explicitly rejected (no SQLite fallback)."""
    with pytest.raises(ValueError, match="SQLite"):
        database._normalize_database_url("sqlite:///local.db")


def test_postgres_url_normalization():
    """Verify standard Postgres URIs normalize to SQLAlchemy + Psycopg 3."""
    url = database._normalize_database_url("postgresql://user:pass@host:5432/postgres")
    assert url.startswith("postgresql+psycopg://")
    url2 = database._normalize_database_url("postgres://user:pass@host:5432/postgres")
    assert url2.startswith("postgresql+psycopg://")


def test_error_sanitization_strips_credentials(monkeypatch):
    """Ensure passwords and full DATABASE_URL never appear in error strings."""
    secret = "super_secret_pw_12345"
    monkeypatch.setenv("DATABASE_URL", f"postgresql+psycopg://postgres.abc:{secret}@db.example.com:5432/postgres")
    exc = RuntimeError(f"Connection failed for postgresql+psycopg://postgres.abc:{secret}@db.example.com:5432/postgres")
    sanitized = database._sanitize_error(exc)
    assert secret not in sanitized
    assert "postgres.abc" not in sanitized


def test_detection_deduplication_throttle(monkeypatch):
    """Verify repeated identical YOLO detections are throttled without spamming DB."""
    svc = DatabasePersistenceService()
    svc.detection_cooldown_sec = 10.0
    svc.detection_min_confidence = 0.50

    enqueued = []
    monkeypatch.setattr(svc, "_enqueue", lambda job: (enqueued.append(job) or True))

    # Below confidence threshold -> skipped
    assert svc.record_detection_if_meaningful("laptop", 0.30, [10, 10, 100, 100]) is False
    # First meaningful detection -> accepted
    assert svc.record_detection_if_meaningful("laptop", 0.85, [10, 10, 100, 100]) is True
    # Duplicate frame with same bbox & confidence -> skipped
    assert svc.record_detection_if_meaningful("laptop", 0.86, [12, 12, 102, 102]) is False
    # Different class -> accepted
    assert svc.record_detection_if_meaningful("bottle", 0.80, [200, 50, 260, 190]) is True
    # Significantly moved bbox -> accepted
    assert svc.record_detection_if_meaningful("laptop", 0.85, [300, 300, 420, 420]) is True

    assert len(enqueued) == 3


def test_database_unavailable_graceful_behavior(monkeypatch):
    """Verify API stays online and returns clean 503/disconnected when DB is unavailable."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    database.reset_engine()

    client = TestClient(app)

    # Core VisionLogix status remains unaffected
    status_res = client.get("/api/status")
    assert status_res.status_code == 200
    assert status_res.json()["backend_online"] is True

    # Health & stats report unconfigured/disconnected gracefully (no 500)
    health_res = client.get("/api/database/health")
    assert health_res.status_code == 200
    health = health_res.json()
    assert health["connected"] is False
    assert health["configured"] is False
    assert health["status"] == "unconfigured"

    stats_res = client.get("/api/database/stats")
    assert stats_res.status_code == 200
    assert stats_res.json()["connected"] is False

    # List endpoints return 503 clearly rather than faking data with SQLite
    for ep in (
        "/api/database/packing-orders",
        "/api/database/packing-events",
        "/api/database/detections",
        "/api/database/inventory",
        "/api/database/routing-history",
        "/api/database/mistake-predictions",
        "/api/database/snapshots",
    ):
        res = client.get(ep)
        assert res.status_code == 503, f"Expected 503 on {ep}, got {res.status_code}"

    # Restore real env state for any subsequent live tests
    database.load_dotenv(dotenv_path=database.ENV_PATH, override=False)
    database.reset_engine()


def test_live_supabase_rest_connection_and_crud():
    """Run live Supabase HTTPS REST verification when SUPABASE_URL + SUPABASE_ANON_KEY are set."""
    if not supabase_client.is_configured():
        pytest.skip("SUPABASE_URL and SUPABASE_ANON_KEY not yet configured in .env.")
    status = supabase_client.check_connection(verify_tables=True)
    if not status.get("connected"):
        pytest.skip(f"Supabase REST unreachable: {status.get('last_error')}")
    if not status.get("tables_initialized"):
        pytest.skip(
            f"Supabase REST connected, but missing tables: {status.get('missing_tables')}. "
            "Run supabase_schema.sql in Supabase SQL Editor."
        )

    tag = uuid.uuid4().hex[:8]
    created = {}
    try:
        # Packing order + event
        order = supabase_client.insert_row(
            "packing_orders",
            {
                "order_code": f"TEST-REST-{tag}",
                "order_name": "REST Integration Test",
                "expected_items": ["laptop"],
                "status": "in_progress",
            },
        )
        created["packing_orders"] = order["id"]
        supabase_client.insert_row(
            "packing_events",
            {
                "order_id": order["id"],
                "detected_item": "laptop",
                "expected_item": "laptop",
                "event_type": "correct",
                "confidence": 0.91,
            },
        )
        # Detection
        det = supabase_client.insert_row(
            "detection_logs",
            {
                "object_class": f"test_rest_{tag}",
                "confidence": 0.87,
                "bounding_box": [10, 20, 110, 120],
                "model_name": "yolov8n.pt",
            },
        )
        created["detection_logs"] = det["id"]
        # Inventory CRUD
        shelves = supabase_client.list_rows("warehouse_shelves", order_by="shelf_code", desc=False, limit=1)
        shelf_id = shelves[0]["id"] if shelves else None
        item = supabase_client.insert_row(
            "inventory_items",
            {
                "item_name": f"REST Item {tag}",
                "item_class": "laptop",
                "quantity": 1,
                "shelf_id": shelf_id,
                "status": "in_stock",
            },
        )
        created["inventory_items"] = item["id"]
        updated = supabase_client.update_rows(
            "inventory_items", {"id": f"eq.{item['id']}"}, {"quantity": 4, "status": "allocated"}
        )
        assert updated and updated[0]["quantity"] == 4
        # Routing
        route = supabase_client.insert_row(
            "routing_logs",
            {
                "source_location": "PACKING_STATION_1",
                "destination_shelf": f"TEST-{tag}",
                "waypoints": [[0, 0], [1, 1]],
                "route_distance": 1.41,
                "route_status": "computed",
            },
        )
        created["routing_logs"] = route["id"]
        # Mistake prediction
        pred = supabase_client.insert_row(
            "mistake_predictions",
            {
                "predicted_item": "cup",
                "expected_item": "laptop",
                "risk_level": "medium",
                "confidence": 0.65,
                "prediction_status": "active",
            },
        )
        created["mistake_predictions"] = pred["id"]
        # Snapshot
        snap = supabase_client.insert_row(
            "snapshots",
            {
                "filename": f"test_rest_{tag}.jpg",
                "file_path": f"snapshots/test_rest_{tag}.jpg",
                "metadata": {"source": "pytest-rest", "tag": tag},
            },
        )
        created["snapshots"] = snap["id"]

        client = TestClient(app)
        assert client.get("/api/database/health").json()["connected"] is True
        assert client.get("/api/database/stats").json()["connected"] is True
        for ep in (
            "/api/database/packing-orders",
            "/api/database/packing-events",
            "/api/database/detections",
            "/api/database/inventory",
            "/api/database/shelves",
            "/api/database/routing-history",
            "/api/database/mistake-predictions",
            "/api/database/snapshots",
        ):
            assert client.get(ep).status_code == 200, f"Failed GET {ep}"
    finally:
        for table, row_id in created.items():
            try:
                supabase_client.delete_rows(table, {"id": f"eq.{row_id}"})
            except Exception:
                pass


def _require_live_supabase():
    """Skip live tests if DATABASE_URL is not configured or cannot connect."""
    if not database.is_configured():
        pytest.skip("DATABASE_URL is not configured in .env; live Supabase test skipped.")
    health = database.check_connection(update_status=True)
    if not health.get("connected"):
        pytest.skip(f"Supabase PostgreSQL unreachable: {health.get('last_error')}")


def test_live_supabase_connection_and_schema():
    """Verify real Supabase PostgreSQL connection and table creation."""
    _require_live_supabase()
    ok = database.init_db(seed_defaults=True)
    assert ok is True
    health = database.check_connection(update_status=True)
    assert health["connected"] is True
    assert health["provider"] == "Supabase PostgreSQL"


def test_live_supabase_crud_lifecycle():
    """Run safe insert/read/update/delete CRUD tests across all entities and clean up."""
    _require_live_supabase()
    assert database.init_db(seed_defaults=True) is True

    tag = uuid.uuid4().hex[:8]
    created_order_id = None
    created_det_id = None
    created_item_id = None
    created_route_id = None
    created_pred_id = None
    created_snap_id = None

    try:
        with database.session_scope() as session:
            assert session is not None
            packing_repo = PackingRepository(session)
            det_repo = DetectionRepository(session)
            wh_repo = WarehouseRepository(session)
            route_repo = RoutingRepository(session)
            pred_repo = MistakePredictionRepository(session)
            snap_repo = SnapshotRepository(session)

            # 1. Packing Order create/read/update
            order = packing_repo.create_order(
                PackingOrderCreate(
                    order_code=f"TEST-{tag}",
                    order_name="Integration Test Order",
                    expected_items=["laptop", "mouse"],
                    status="in_progress",
                )
            )
            created_order_id = order.id
            fetched_order = packing_repo.get_order_by_code(f"TEST-{tag}")
            assert fetched_order is not None
            assert fetched_order.order_name == "Integration Test Order"

            updated_order = packing_repo.update_order(
                order.id, PackingOrderUpdate(status="completed")
            )
            assert updated_order is not None
            assert updated_order.completed_at is not None

            # 2. Packing Event create/read
            event = packing_repo.create_event(
                PackingEventCreate(
                    order_id=order.id,
                    detected_item="laptop",
                    expected_item="laptop",
                    event_type="correct",
                    confidence=0.92,
                )
            )
            assert event.id > 0

            # 3. Detection log create/read
            det = det_repo.create(
                DetectionLogCreate(
                    object_class=f"test_laptop_{tag}",
                    confidence=0.88,
                    bounding_box=[10, 20, 300, 220],
                    model_name="yolov8n.pt",
                )
            )
            created_det_id = det.id
            dets = det_repo.list_detections(object_class=f"test_laptop_{tag}")
            assert len(dets) == 1

            # 4. Inventory CRUD
            shelves = wh_repo.list_shelves()
            shelf_id = shelves[0].id if shelves else None
            item = wh_repo.create_item(
                InventoryItemCreate(
                    item_name=f"Test Parcel {tag}",
                    item_class="laptop",
                    quantity=2,
                    shelf_id=shelf_id,
                    status="in_stock",
                )
            )
            created_item_id = item.id
            updated_item = wh_repo.update_item(item.id, InventoryItemUpdate(quantity=3, status="allocated"))
            assert updated_item is not None
            assert updated_item.quantity == 3
            assert updated_item.status == "allocated"

            # 5. Routing log create/read
            route = route_repo.create(
                RoutingLogCreate(
                    source_location="PACKING_STATION_1",
                    destination_shelf=f"TEST-{tag}",
                    waypoints=[[0, 0], [1, 0], [2, 1]],
                    route_distance=3.41,
                    route_status="computed",
                )
            )
            created_route_id = route.id
            routes = route_repo.list_routes(destination_shelf=f"TEST-{tag}")
            assert len(routes) == 1

            # 6. Mistake prediction create/read
            pred = pred_repo.create(
                MistakePredictionCreate(
                    predicted_item=f"wrong_item_{tag}",
                    expected_item="laptop",
                    risk_level="high",
                    confidence=0.77,
                    prediction_status="active",
                )
            )
            created_pred_id = pred.id

            # 7. Snapshot metadata create/read
            snap = snap_repo.create(
                SnapshotCreate(
                    filename=f"test_snap_{tag}.jpg",
                    file_path=f"snapshots/test_snap_{tag}.jpg",
                    metadata={"source": "pytest", "tag": tag},
                )
            )
            created_snap_id = snap.id
            assert snap_repo.get_by_filename(f"test_snap_{tag}.jpg") is not None

        # Verify read endpoints through FastAPI
        client = TestClient(app)
        assert client.get("/api/database/health").json()["connected"] is True
        assert client.get("/api/database/stats").json()["connected"] is True
        assert client.get("/api/database/packing-orders").status_code == 200
        assert client.get("/api/database/packing-events").status_code == 200
        assert client.get("/api/database/detections").status_code == 200
        assert client.get("/api/database/inventory").status_code == 200
        assert client.get("/api/database/routing-history").status_code == 200
        assert client.get("/api/database/mistake-predictions").status_code == 200
        assert client.get("/api/database/snapshots").status_code == 200
    finally:
        # Remove ONLY records created by this test run
        try:
            with database.session_scope() as session:
                if session is not None:
                    if created_order_id:
                        PackingRepository(session).delete_order(created_order_id)
                    if created_det_id:
                        DetectionRepository(session).delete(created_det_id)
                    if created_item_id:
                        WarehouseRepository(session).delete_item(created_item_id)
                    if created_route_id:
                        RoutingRepository(session).delete(created_route_id)
                    if created_pred_id:
                        MistakePredictionRepository(session).delete(created_pred_id)
                    if created_snap_id:
                        SnapshotRepository(session).delete(created_snap_id)
        except Exception:
            pass
