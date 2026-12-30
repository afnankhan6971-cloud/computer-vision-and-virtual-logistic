"""VisionLogix Web API Server (FastAPI).

Provides:
- REST API for camera controls (start/stop/restart), snapshots, detections, and settings.
- Real-time multipart MJPEG video streaming at /api/camera/stream.
- WebSocket live telemetry feed at /ws/telemetry.
- Serves static VisionLogix web dashboard.
"""

import asyncio
from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.api.database_routes import router as database_router
from src.api.pipeline import pipeline
from src.database import dispose_engine, init_db, is_available, session_scope
from src.repositories import WarehouseRepository
from src.services.db_persistence import active_backend_mode, db_persistence
from src.supabase_client import supabase_client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("visionlogix.api")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
STATIC_DIR = BASE_DIR / "web"
SNAPSHOTS_DIR = BASE_DIR / "snapshots"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle startup and shutdown handler."""
    logger.info("VisionLogix Web Backend starting up...")
    SNAPSHOTS_DIR.mkdir(exist_ok=True)
    # Check Supabase REST API first (Option 2), else initialize SQLAlchemy PostgreSQL (Option 1)
    if active_backend_mode() == "supabase_rest":
        status = supabase_client.check_connection(verify_tables=True)
        if status.get("connected") and status.get("tables_initialized"):
            logger.info("Supabase REST (HTTPS) connected and all 8 tables verified.")
        elif status.get("connected"):
            logger.warning(status.get("last_error") or "Supabase connected; run supabase_schema.sql.")
        else:
            logger.warning("Supabase REST unavailable: %s", status.get("last_error"))
    else:
        init_db(seed_defaults=True)
    yield
    logger.info("VisionLogix Web Backend shutting down. Releasing camera hardware and DB pool...")
    pipeline.stop()
    db_persistence.shutdown()
    dispose_engine()


app = FastAPI(
    title="VisionLogix API",
    description="Virtual Logistics Vision System & Live Camera Pipeline",
    version="2.2.0",
    lifespan=lifespan,
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register Supabase PostgreSQL database API routes
app.include_router(database_router)


# -----------------------------------------------------------------------------
# Request & Response Schemas
# -----------------------------------------------------------------------------

class CameraActionRequest(BaseModel):
    source: Optional[str] = Field("macbook", description="Camera source: 'macbook' or 'iphone'")


class ConfidenceRequest(BaseModel):
    confidence: float = Field(..., ge=0.05, le=0.95, description="Confidence threshold between 0.05 and 0.95")


# -----------------------------------------------------------------------------
# REST Endpoints: Camera Control & Streaming
# -----------------------------------------------------------------------------

@app.get("/api/status")
def get_system_status():
    """Return live system telemetry, camera state, and active detections."""
    return pipeline.get_telemetry()


@app.post("/api/camera/start")
def start_camera(req: CameraActionRequest = CameraActionRequest()):
    """Start video acquisition on the specified camera source."""
    success, message = pipeline.start(source=req.source or "macbook")
    if not success:
        raise HTTPException(status_code=500, detail=message)
    return {"success": True, "message": message, "active_source": pipeline.active_source}


@app.post("/api/camera/stop")
def stop_camera():
    """Stop video acquisition and release the camera device."""
    success, message = pipeline.stop()
    return {"success": success, "message": message}


@app.post("/api/camera/restart")
def restart_camera(req: CameraActionRequest = CameraActionRequest()):
    """Restart camera acquisition with current or new source."""
    success, message = pipeline.restart(source=req.source)
    if not success:
        raise HTTPException(status_code=500, detail=message)
    return {"success": True, "message": message, "active_source": pipeline.active_source}


@app.get("/api/camera/sources")
def list_camera_sources():
    """List available camera devices and report real hardware connection status."""
    return {"sources": pipeline.list_sources()}


@app.get("/api/camera/stream")
def stream_camera():
    """MJPEG live video stream endpoint for HTML <img> element."""
    return StreamingResponse(
        pipeline.frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate, pre-check=0, post-check=0, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/api/camera/frame")
def get_current_frame():
    """Return the single latest JPEG frame."""
    frame_bytes = pipeline.get_latest_jpeg()
    if not frame_bytes:
        raise HTTPException(status_code=404, detail="No frame available.")
    return Response(
        content=frame_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


# -----------------------------------------------------------------------------
# REST Endpoints: Snapshots & Gallery
# -----------------------------------------------------------------------------

@app.post("/api/snapshot")
def capture_snapshot():
    """Capture the current annotated camera frame and save to snapshots directory."""
    try:
        record = pipeline.capture_snapshot()
        return {"success": True, "snapshot": record}
    except Exception as e:
        logger.exception(f"Snapshot capture failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/snapshots")
def get_snapshots():
    """List all saved snapshots with metadata and file paths."""
    return {"snapshots": pipeline.list_snapshots()}


@app.get("/api/snapshots/{filename}")
def get_snapshot_file(filename: str):
    """Serve a specific snapshot image from disk."""
    file_path = SNAPSHOTS_DIR / filename
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"Snapshot '{filename}' not found.")
    return FileResponse(file_path, media_type="image/jpeg")


# -----------------------------------------------------------------------------
# REST Endpoints: Detections & Settings
# -----------------------------------------------------------------------------

@app.get("/api/detections")
def get_detections():
    """Return active detections and recent history."""
    return {
        "active_detections": pipeline.active_detections,
        "recent_history": list(pipeline.detections_history),
        "total_active": len(pipeline.active_detections),
    }


@app.post("/api/settings/confidence")
def set_confidence(req: ConfidenceRequest):
    """Adjust YOLO detection confidence threshold."""
    new_conf = pipeline.set_confidence(req.confidence)
    return {"success": True, "confidence_threshold": new_conf}


@app.post("/api/settings/device")
def toggle_device():
    """Toggle YOLO device between CPU and Apple Silicon MPS."""
    success, dev, msg = pipeline.toggle_device()
    return {"success": success, "current_device": dev, "message": msg}


@app.post("/api/settings/coplanar")
def toggle_coplanar():
    """Toggle user physical confirmation of table coplanarity."""
    val = pipeline.toggle_coplanar()
    return {"success": True, "coplanar_confirmed": val}


# -----------------------------------------------------------------------------
# REST Endpoints: 3D Warehouse Shelf Model
# -----------------------------------------------------------------------------

@app.get("/api/warehouse/shelves")
def get_warehouse_shelves():
    """Return warehouse shelf inventory layout with explicit distinction between real and demo data."""
    # Data model prepared for logistics workflow
    latest_meas = pipeline.latest_measurement
    has_valid_laptop = latest_meas.get("detected") and latest_meas.get("is_valid_boundary")

    shelves = [
        {
            "id": "A-101",
            "section": "Standard Parcels",
            "tier": 1,
            "max_volume_cm3": 35000,
            "max_weight_kg": 15.0,
            "current_utilization_pct": 65,
            "status": "OCCUPIED",
            "data_mode": "DEMO DATA",
            "items": [
                {"name": "Carton Box Small", "dims_cm": [25.0, 18.0, 12.0], "weight_kg": 2.2, "mode": "DEMO DATA"}
            ],
            "position": [-3.0, 0.6, -1.5],
        },
        {
            "id": "A-102",
            "section": "Standard Parcels",
            "tier": 2,
            "max_volume_cm3": 45000,
            "max_weight_kg": 20.0,
            "current_utilization_pct": 20,
            "status": "AVAILABLE",
            "data_mode": "DEMO DATA",
            "items": [
                {"name": "Electronics Pouch", "dims_cm": [20.0, 15.0, 5.0], "weight_kg": 0.8, "mode": "DEMO DATA"}
            ],
            "position": [-3.0, 1.8, -1.5],
        },
        {
            "id": "B-201",
            "section": "High-Value Tech Shelving",
            "tier": 1,
            "max_volume_cm3": 60000,
            "max_weight_kg": 25.0,
            "current_utilization_pct": 80 if has_valid_laptop else 10,
            "status": "RESERVED" if has_valid_laptop else "AVAILABLE",
            "data_mode": "REAL PIPELINE ITEM" if has_valid_laptop else "AVAILABLE",
            "items": (
                [
                    {
                        "name": "Detected Laptop Chassis",
                        "status": latest_meas.get("validation_status", "DETECTED"),
                        "dims_px": [latest_meas.get("length_px", 0), latest_meas.get("width_px", 0)],
                        "dims_cm": [latest_meas.get("estimated_length_cm"), latest_meas.get("estimated_width_cm")]
                        if latest_meas.get("estimated_length_cm")
                        else "CALIBRATION_PENDING",
                        "mode": "REAL PIPELINE (UNVERIFIED SCALE)"
                        if not latest_meas.get("estimated_length_cm")
                        else "REAL PIPELINE (CALIBRATED)",
                    }
                ]
                if has_valid_laptop
                else []
            ),
            "position": [0.0, 0.6, -1.5],
        },
        {
            "id": "B-202",
            "section": "High-Value Tech Shelving",
            "tier": 2,
            "max_volume_cm3": 60000,
            "max_weight_kg": 25.0,
            "current_utilization_pct": 45,
            "status": "AVAILABLE",
            "data_mode": "DEMO DATA",
            "items": [
                {"name": "Padded Document Mailer", "dims_cm": [32.0, 24.0, 3.0], "weight_kg": 0.5, "mode": "DEMO DATA"}
            ],
            "position": [0.0, 1.8, -1.5],
        },
        {
            "id": "C-301",
            "section": "Oversize Staging",
            "tier": 1,
            "max_volume_cm3": 120000,
            "max_weight_kg": 50.0,
            "current_utilization_pct": 30,
            "status": "AVAILABLE",
            "data_mode": "DEMO DATA",
            "items": [],
            "position": [3.0, 0.6, -1.5],
        },
        {
            "id": "C-302",
            "section": "Oversize Staging",
            "tier": 2,
            "max_volume_cm3": 120000,
            "max_weight_kg": 50.0,
            "current_utilization_pct": 0,
            "status": "AVAILABLE",
            "data_mode": "DEMO DATA",
            "items": [],
            "position": [3.0, 1.8, -1.5],
        },
    ]

    db_synced = False
    if active_backend_mode() == "supabase_rest" and supabase_client.is_available():
        try:
            db_shelves_list = supabase_client.list_rows(
                "warehouse_shelves", order_by="shelf_code", desc=False, limit=100
            )
            db_items_list = supabase_client.list_rows("inventory_items", limit=500)
            items_by_shelf = {}
            for item in db_items_list:
                sid = item.get("shelf_id")
                if sid is not None:
                    items_by_shelf.setdefault(sid, []).append(item)
            if db_shelves_list:
                db_synced = True
                db_map = {r["shelf_code"]: r for r in db_shelves_list}
                for shelf in shelves:
                    row = db_map.get(shelf["id"])
                    if not row:
                        continue
                    shelf["position"] = [row["position_x"], row["position_y"], row["position_z"]]
                    shelf["max_volume_cm3"] = row["capacity"]
                    if row["capacity"] > 0 and not (shelf["id"] == "B-201" and has_valid_laptop):
                        shelf["current_utilization_pct"] = round(
                            min(100.0, (row["occupied_volume"] / row["capacity"]) * 100.0)
                        )
                        shelf["status"] = str(row["status"]).upper()
                    row_items = items_by_shelf.get(row["id"], [])
                    if row_items:
                        shelf["items"] = [
                            {
                                "name": it["item_name"],
                                "class": it["item_class"],
                                "quantity": it["quantity"],
                                "status": str(it["status"]).upper(),
                                "mode": "DEMO DATA" if it["status"] == "demo" else "DATABASE ITEM",
                            }
                            for it in row_items
                        ]
                        shelf["data_mode"] = "DATABASE"
        except Exception as exc:
            logger.warning(f"Falling back to static shelf telemetry (Supabase REST unavailable): {exc}")
    elif is_available():
        try:
            with session_scope() as session:
                if session is not None:
                    db_shelves = {
                        row.shelf_code: row
                        for row in WarehouseRepository(session).list_shelves()
                    }
                    if db_shelves:
                        db_synced = True
                        for shelf in shelves:
                            db_row = db_shelves.get(shelf["id"])
                            if db_row is None:
                                continue
                            shelf["position"] = [db_row.position_x, db_row.position_y, db_row.position_z]
                            shelf["max_volume_cm3"] = db_row.capacity
                            if db_row.capacity > 0 and not (shelf["id"] == "B-201" and has_valid_laptop):
                                shelf["current_utilization_pct"] = round(
                                    min(100.0, (db_row.occupied_volume / db_row.capacity) * 100.0)
                                )
                                shelf["status"] = db_row.status.upper()
                            if db_row.items:
                                shelf["items"] = [
                                    {
                                        "name": item.item_name,
                                        "class": item.item_class,
                                        "quantity": item.quantity,
                                        "status": item.status.upper(),
                                        "mode": "DEMO DATA" if item.status == "demo" else "DATABASE ITEM",
                                    }
                                    for item in db_row.items
                                ]
                                shelf["data_mode"] = "DATABASE"
        except Exception as exc:
            logger.warning(f"Falling back to static shelf telemetry (DB unavailable): {exc}")

    return {
        "warehouse_id": "VL-DISTRIBUTION-HUB-01",
        "shelves": shelves,
        "total_shelves": len(shelves),
        "pipeline_item_assigned": has_valid_laptop,
        "database_synced": db_synced,
        "allocation_status": (
            "ALLOCATION_BLOCKED: Physical metric scale uncalibrated. Centimeter dimensions required for volumetric fit."
            if (has_valid_laptop and latest_meas.get("estimated_length_cm") is None)
            else "OPTIMAL_FIT_CONFIRMED"
            if (has_valid_laptop and latest_meas.get("estimated_length_cm") is not None)
            else "AWAITING_OBJECT_DETECTION"
        ),
    }


# -----------------------------------------------------------------------------
# WebSocket: Real-time Telemetry Broadcast
# -----------------------------------------------------------------------------

@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket):
    """Broadcast real-time telemetry, detections, and metrics to UI clients at 20 Hz."""
    await websocket.accept()
    logger.info("WebSocket telemetry client connected.")
    try:
        while True:
            telemetry = pipeline.get_telemetry()
            await websocket.send_json(telemetry)
            await asyncio.sleep(0.05)  # 20 Hz update loop
    except WebSocketDisconnect:
        logger.info("WebSocket telemetry client disconnected.")
    except Exception as e:
        logger.warning(f"WebSocket client session terminated: {e}")


# -----------------------------------------------------------------------------
# Static Files & Frontend SPA Entry
# -----------------------------------------------------------------------------

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    """Serve the VisionLogix dashboard single-page application."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse(
            status_code=503,
            content={"message": "Frontend static files not yet compiled in web/ directory."},
        )
    return FileResponse(index_path)
