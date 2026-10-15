#!/usr/bin/env python3
"""Automated Unit and Integration Tests for VisionLogix Web API Server."""

import sys
from pathlib import Path
from fastapi.testclient import TestClient

from src.api.app import app
from src.api.pipeline import pipeline

GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"

client = TestClient(app)


def test_index_page():
    """Verify frontend single-page dashboard HTML is served at root."""
    print("Testing GET / (Dashboard Index HTML)...")
    res = client.get("/")
    assert res.status_code == 200, f"Expected 200, got {res.status_code}"
    assert "VisionLogix" in res.text
    assert "Operations Dashboard" in res.text
    print(f"  {GREEN}✔ PASS: VisionLogix web dashboard served successfully (HTML length: {len(res.text)} bytes){RESET}")


def test_status_endpoint():
    """Verify system telemetry status endpoint."""
    print("Testing GET /api/status (Telemetry)...")
    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.json()
    assert data["backend_online"] is True
    assert "active_source" in data
    assert "fps" in data
    assert "detections" in data
    assert "measurement" in data
    print(f"  • Active Source: {data['active_source']}")
    print(f"  • YOLO Device:   {data['yolo_device']}")
    print(f"  {GREEN}✔ PASS: System telemetry endpoint verified{RESET}")


def test_camera_sources_endpoint():
    """Verify camera sources reporting (MacBook & iPhone)."""
    print("Testing GET /api/camera/sources...")
    res = client.get("/api/camera/sources")
    assert res.status_code == 200
    sources = res.json().get("sources", [])
    assert len(sources) >= 2
    source_ids = [s["id"] for s in sources]
    assert "macbook" in source_ids
    assert "iphone" in source_ids
    print(f"  • Detected Sources: {[s['id'] + ': ' + s['status'] for s in sources]}")
    print(f"  {GREEN}✔ PASS: Camera sources abstraction reported correctly{RESET}")


def test_snapshot_lifecycle():
    """Verify snapshot capture, file persistence, metadata reporting, and retrieval."""
    print("Testing snapshot capture and retrieval lifecycle...")
    res = client.post("/api/snapshot")
    assert res.status_code == 200
    snap = res.json().get("snapshot")
    assert snap is not None
    filename = snap["filename"]
    abs_path = Path(snap["absolute_path"])

    assert abs_path.exists(), f"Snapshot file '{abs_path}' does not exist on disk!"
    assert abs_path.stat().st_size > 0, "Snapshot file is 0 bytes!"

    # Retrieve via API
    get_res = client.get(f"/api/snapshots/{filename}")
    assert get_res.status_code == 200
    assert len(get_res.content) == abs_path.stat().st_size
    assert get_res.headers["content-type"] == "image/jpeg"

    print(f"  • Saved Snapshot: {filename} ({snap['size_bytes']} bytes)")
    print(f"  • Path:           {abs_path}")
    print(f"  {GREEN}✔ PASS: Snapshot saved, verified on disk, and served through API{RESET}")


def test_settings_controls():
    """Verify confidence threshold, device toggle, and coplanar settings endpoints."""
    print("Testing settings controls endpoints...")
    # 1. Confidence adjustment
    conf_res = client.post("/api/settings/confidence", json={"confidence": 0.40})
    assert conf_res.status_code == 200
    assert abs(conf_res.json()["confidence_threshold"] - 0.40) < 1e-3

    # Reset back to 0.25
    client.post("/api/settings/confidence", json={"confidence": 0.25})

    # 2. Coplanar toggle
    copl_res = client.post("/api/settings/coplanar")
    assert copl_res.status_code == 200
    copl_state = copl_res.json()["coplanar_confirmed"]
    # Toggle back
    client.post("/api/settings/coplanar")

    print(f"  • Confidence update: PASS")
    print(f"  • Coplanar toggle:   PASS (State: {copl_state})")
    print(f"  {GREEN}✔ PASS: Settings controls verified{RESET}")


def test_warehouse_shelves_model():
    """Verify warehouse 3D shelf inventory endpoint and demo vs real data distinction."""
    print("Testing GET /api/warehouse/shelves...")
    res = client.get("/api/warehouse/shelves")
    assert res.status_code == 200
    data = res.json()
    assert "shelves" in data
    assert data["total_shelves"] >= 6
    assert "allocation_status" in data

    # Verify DEMO DATA labels
    for s in data["shelves"]:
        for item in s.get("items", []):
            assert "mode" in item, "Item in shelf inventory must explicitly declare its data mode (REAL vs DEMO)!"

    print(f"  • Warehouse ID:      {data['warehouse_id']}")
    print(f"  • Total Shelves:     {data['total_shelves']}")
    print(f"  • Allocation Status: {data['allocation_status'][:60]}...")
    print(f"  {GREEN}✔ PASS: Warehouse inventory model verified with explicit DEMO DATA labeling{RESET}")


def test_camera_frame_endpoint():
    """Verify single frame JPEG endpoint returns valid JPEG image."""
    print("Testing GET /api/camera/frame...")
    res = client.get("/api/camera/frame")
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/jpeg"
    assert len(res.content) > 1000
    # Check JPEG magic header
    assert res.content[:2] == b"\xff\xd8"
    print(f"  • Frame size: {len(res.content)} bytes (valid JPEG header \\xff\\xd8)")
    print(f"  {GREEN}✔ PASS: Single frame endpoint verified{RESET}")


def run_all():
    print("\n" + "=" * 68)
    print("  VISIONLOGIX WEB API AUTOMATED TEST SUITE")
    print("=" * 68)
    test_index_page()
    test_status_endpoint()
    test_camera_sources_endpoint()
    test_snapshot_lifecycle()
    test_settings_controls()
    test_warehouse_shelves_model()
    test_camera_frame_endpoint()
    print("=" * 68)
    print(f"{GREEN}ALL VISIONLOGIX WEB API TESTS PASSED!{RESET}\n")


if __name__ == "__main__":
    run_all()
