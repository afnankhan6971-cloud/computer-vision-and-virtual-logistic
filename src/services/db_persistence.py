"""Non-blocking, deduplicated database persistence service for VisionLogix.

Supports:
1. Supabase HTTPS REST API (`SUPABASE_URL` + `SUPABASE_ANON_KEY`) — Option 2
2. Direct SQLAlchemy + Psycopg 3 (`DATABASE_URL`) — Option 1

Never falls back to SQLite and never stalls or crashes the camera/YOLO loop.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
    DetectionLogCreate,
    InventoryItemCreate,
    MistakePredictionCreate,
    PackingEventCreate,
    PackingOrderCreate,
    PackingOrderUpdate,
    RoutingLogCreate,
    SnapshotCreate,
)
from src.supabase_client import supabase_client

logger = logging.getLogger("visionlogix.db_persistence")


def _bbox_center_distance(b1: Sequence[int], b2: Sequence[int]) -> float:
    c1x = (b1[0] + b1[2]) / 2.0
    c1y = (b1[1] + b1[3]) / 2.0
    c2x = (b2[0] + b2[2]) / 2.0
    c2y = (b2[1] + b2[3]) / 2.0
    return ((c1x - c2x) ** 2 + (c1y - c2y) ** 2) ** 0.5


def active_backend_mode() -> str:
    """Return 'supabase_rest', 'sqlalchemy', or 'none'."""
    if supabase_client.is_configured():
        return "supabase_rest"
    if database.is_configured():
        return "sqlalchemy"
    return "none"


def get_active_db_status() -> Dict[str, Any]:
    """Return sanitized cached status for whichever database backend is active."""
    mode = active_backend_mode()
    if mode == "supabase_rest":
        return supabase_client.get_status()
    return database.get_db_status()


def is_active_backend_ready() -> bool:
    """Return True if the active DB backend is configured and last check succeeded."""
    mode = active_backend_mode()
    if mode == "supabase_rest":
        return supabase_client.is_available()
    if mode == "sqlalchemy":
        return database.is_available()
    return False


class DatabasePersistenceService:
    """Thread-safe asynchronous persistence dispatcher with frame deduplication."""

    def __init__(self, max_queue_size: int = 200):
        self._queue: "queue.Queue[Optional[Callable[[], None]]]" = queue.Queue(maxsize=max_queue_size)
        self._worker: Optional[threading.Thread] = None
        self._worker_lock = threading.Lock()
        self._dedup_lock = threading.Lock()
        self._stopping = False

        self._last_detections: Dict[str, Tuple[float, List[int], float]] = {}
        self._last_packing_events: Dict[Tuple[int, str, str], float] = {}

        self.detection_cooldown_sec = float(os.getenv("DETECTION_LOG_COOLDOWN_SEC", "5.0"))
        self.detection_min_confidence = float(os.getenv("DETECTION_LOG_MIN_CONFIDENCE", "0.50"))
        self.detection_move_threshold_px = float(os.getenv("DETECTION_LOG_MOVE_THRESHOLD_PX", "60.0"))
        self.event_cooldown_sec = float(os.getenv("PACKING_EVENT_COOLDOWN_SEC", "3.0"))

    def _ensure_worker(self) -> None:
        with self._worker_lock:
            if self._stopping:
                return
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._run_worker,
                    name="VisionLogixDBWriter",
                    daemon=True,
                )
                self._worker.start()

    def _run_worker(self) -> None:
        while True:
            try:
                job = self._queue.get(timeout=0.5)
            except queue.Empty:
                if self._stopping:
                    break
                continue

            if job is None:
                self._queue.task_done()
                break

            try:
                job()
            except Exception as exc:
                logger.warning("Background DB write skipped due to error: %s", exc)
            finally:
                self._queue.task_done()

    def _enqueue(self, job: Callable[[], None]) -> bool:
        if not is_active_backend_ready():
            return False
        self._ensure_worker()
        try:
            self._queue.put_nowait(job)
            return True
        except queue.Full:
            logger.debug("DB persistence queue full; dropping non-critical telemetry event.")
            return False

    def shutdown(self, timeout_sec: float = 2.0) -> None:
        """Stop background writer thread cleanly."""
        self._stopping = True
        worker = self._worker
        if worker and worker.is_alive():
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            worker.join(timeout=timeout_sec)
        self._worker = None
        self._stopping = False

    # -------------------------------------------------------------------------
    # Meaningful YOLO Detection Persistence (Throttled & Deduplicated)
    # -------------------------------------------------------------------------

    def record_detection_if_meaningful(
        self,
        object_class: str,
        confidence: float,
        bounding_box: Sequence[int],
        model_name: str = "yolov8n.pt",
        force: bool = False,
    ) -> bool:
        conf = float(confidence)
        if not force and conf < self.detection_min_confidence:
            return False

        bbox = [int(v) for v in bounding_box[:4]]
        now = time.monotonic()

        with self._dedup_lock:
            prev = self._last_detections.get(object_class)
            if not force and prev is not None:
                prev_ts, prev_bbox, prev_conf = prev
                elapsed = now - prev_ts
                moved_px = _bbox_center_distance(bbox, prev_bbox)
                conf_delta = abs(conf - prev_conf)
                if elapsed < self.detection_cooldown_sec and moved_px < self.detection_move_threshold_px and conf_delta < 0.15:
                    return False
            self._last_detections[object_class] = (now, bbox, conf)

        payload = DetectionLogCreate(
            object_class=object_class,
            confidence=max(0.0, min(1.0, conf)),
            bounding_box=bbox,
            model_name=model_name,
        )

        def _write() -> None:
            mode = active_backend_mode()
            if mode == "supabase_rest":
                supabase_client.insert_row("detection_logs", payload.model_dump())
            elif mode == "sqlalchemy":
                with database.session_scope() as session:
                    if session is not None:
                        DetectionRepository(session).create(payload)

        return self._enqueue(_write)

    # -------------------------------------------------------------------------
    # Snapshot Persistence
    # -------------------------------------------------------------------------

    def record_snapshot_metadata(
        self,
        filename: str,
        file_path: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        payload = SnapshotCreate(
            filename=filename,
            file_path=file_path,
            metadata=dict(metadata or {}),
        )

        def _write() -> None:
            mode = active_backend_mode()
            if mode == "supabase_rest":
                existing = supabase_client.list_rows(
                    "snapshots", filters={"filename": f"eq.{payload.filename}"}, limit=1
                )
                if not existing:
                    supabase_client.insert_row(
                        "snapshots",
                        {
                            "filename": payload.filename,
                            "file_path": payload.file_path,
                            "metadata": payload.snapshot_metadata,
                        },
                    )
            elif mode == "sqlalchemy":
                with database.session_scope() as session:
                    if session is not None:
                        repo = SnapshotRepository(session)
                        if repo.get_by_filename(payload.filename) is None:
                            repo.create(payload)

        return self._enqueue(_write)

    # -------------------------------------------------------------------------
    # Reusable Hooks for Packing, Inventory, Routing & Mistake Prediction
    # -------------------------------------------------------------------------

    def record_packing_order(self, payload: PackingOrderCreate) -> Optional[int]:
        try:
            mode = active_backend_mode()
            if mode == "supabase_rest":
                body = payload.model_dump()
                if body.get("status") == "completed":
                    body["completed_at"] = datetime.now(timezone.utc).isoformat()
                row = supabase_client.insert_row("packing_orders", body)
                return int(row["id"]) if row and "id" in row else None
            if mode == "sqlalchemy":
                with database.session_scope() as session:
                    if session is None:
                        return None
                    return PackingRepository(session).create_order(payload).id
        except Exception as exc:
            logger.warning("Failed to persist packing order: %s", exc)
        return None

    def update_packing_order(self, order_id: int, payload: PackingOrderUpdate) -> bool:
        try:
            mode = active_backend_mode()
            if mode == "supabase_rest":
                body = payload.model_dump(exclude_none=True, mode="json")
                if body.get("status") == "completed" and "completed_at" not in body:
                    body["completed_at"] = datetime.now(timezone.utc).isoformat()
                rows = supabase_client.update_rows("packing_orders", {"id": f"eq.{order_id}"}, body)
                return bool(rows)
            if mode == "sqlalchemy":
                with database.session_scope() as session:
                    if session is None:
                        return False
                    return PackingRepository(session).update_order(order_id, payload) is not None
        except Exception as exc:
            logger.warning("Failed to update packing order %s: %s", order_id, exc)
        return False

    def record_packing_event(self, payload: PackingEventCreate, force: bool = False) -> bool:
        sig = (payload.order_id, payload.detected_item, payload.event_type)
        now = time.monotonic()
        with self._dedup_lock:
            prev_ts = self._last_packing_events.get(sig)
            if not force and prev_ts is not None and (now - prev_ts) < self.event_cooldown_sec:
                return False
            self._last_packing_events[sig] = now

        def _write() -> None:
            mode = active_backend_mode()
            if mode == "supabase_rest":
                supabase_client.insert_row("packing_events", payload.model_dump())
            elif mode == "sqlalchemy":
                with database.session_scope() as session:
                    if session is not None:
                        PackingRepository(session).create_event(payload)

        return self._enqueue(_write)

    def record_routing_result(self, payload: RoutingLogCreate) -> bool:
        def _write() -> None:
            mode = active_backend_mode()
            if mode == "supabase_rest":
                supabase_client.insert_row("routing_logs", payload.model_dump())
            elif mode == "sqlalchemy":
                with database.session_scope() as session:
                    if session is not None:
                        RoutingRepository(session).create(payload)

        return self._enqueue(_write)

    def record_mistake_prediction(self, payload: MistakePredictionCreate) -> bool:
        def _write() -> None:
            mode = active_backend_mode()
            if mode == "supabase_rest":
                supabase_client.insert_row("mistake_predictions", payload.model_dump())
            elif mode == "sqlalchemy":
                with database.session_scope() as session:
                    if session is not None:
                        MistakePredictionRepository(session).create(payload)

        return self._enqueue(_write)

    def record_inventory_item(self, payload: InventoryItemCreate) -> Optional[int]:
        try:
            mode = active_backend_mode()
            if mode == "supabase_rest":
                row = supabase_client.insert_row("inventory_items", payload.model_dump())
                return int(row["id"]) if row and "id" in row else None
            if mode == "sqlalchemy":
                with database.session_scope() as session:
                    if session is None:
                        return None
                    return WarehouseRepository(session).create_item(payload).id
        except Exception as exc:
            logger.warning("Failed to persist inventory item: %s", exc)
        return None

    def update_shelf_allocation(
        self,
        shelf_code: str,
        occupied_volume: Optional[float] = None,
        status: Optional[str] = None,
    ) -> bool:
        def _write() -> None:
            mode = active_backend_mode()
            if mode == "supabase_rest":
                body: Dict[str, Any] = {}
                if occupied_volume is not None:
                    body["occupied_volume"] = max(0.0, float(occupied_volume))
                if status is not None:
                    body["status"] = status
                if body:
                    supabase_client.update_rows(
                        "warehouse_shelves", {"shelf_code": f"eq.{shelf_code}"}, body
                    )
            elif mode == "sqlalchemy":
                with database.session_scope() as session:
                    if session is not None:
                        WarehouseRepository(session).update_shelf_allocation(
                            shelf_code=shelf_code,
                            occupied_volume=occupied_volume,
                            status=status,
                        )

        return self._enqueue(_write)

    # -------------------------------------------------------------------------
    # Aggregate Stats
    # -------------------------------------------------------------------------

    def get_database_stats(self) -> Dict[str, Any]:
        mode = active_backend_mode()
        status = get_active_db_status()
        base = {
            "connected": False,
            "provider": status.get("provider", "Supabase REST (HTTPS)"),
            "packing_orders": 0,
            "packing_events": 0,
            "detection_logs": 0,
            "inventory_items": 0,
            "warehouse_shelves": 0,
            "routing_logs": 0,
            "mistake_predictions": 0,
            "snapshots": 0,
            "last_connected_at": status.get("last_connected_at"),
            "last_error": status.get("last_error"),
        }

        if mode == "none":
            return base

        if mode == "supabase_rest":
            try:
                counts = supabase_client.get_table_counts()
                base.update(counts)
                base["connected"] = True
                base["last_connected_at"] = supabase_client.get_status().get("last_connected_at")
                base["last_error"] = None
            except Exception as exc:
                updated = supabase_client.get_status()
                base["connected"] = False
                base["last_error"] = updated.get("last_error") or str(exc)
            return base

        try:
            with database.session_scope() as session:
                if session is None:
                    return base
                packing_repo = PackingRepository(session)
                det_repo = DetectionRepository(session)
                wh_repo = WarehouseRepository(session)
                route_repo = RoutingRepository(session)
                mistake_repo = MistakePredictionRepository(session)
                snap_repo = SnapshotRepository(session)
                base.update(
                    {
                        "connected": True,
                        "packing_orders": packing_repo.count_orders(),
                        "packing_events": packing_repo.count_events(),
                        "detection_logs": det_repo.count(),
                        "inventory_items": wh_repo.count_items(),
                        "warehouse_shelves": wh_repo.count_shelves(),
                        "routing_logs": route_repo.count(),
                        "mistake_predictions": mistake_repo.count(),
                        "snapshots": snap_repo.count(),
                    }
                )
        except Exception as exc:
            updated = database.get_db_status()
            base["connected"] = False
            base["last_error"] = updated.get("last_error") or str(exc)

        return base


# Global singleton persistence service
db_persistence = DatabasePersistenceService()
