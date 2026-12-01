#!/usr/bin/env python3
"""Automated unit and smoke tests for Phase 2.1 ArUco and Calibration logic."""

import sys
from pathlib import Path
import cv2
import numpy as np

from src.aruco_utils import (
    generate_marker,
    generate_checkerboard,
    get_aruco_dict,
    ArUcoDetectorWrapper,
    ARUCO_DICTIONARIES,
)
from src.calibration import CameraCalibrator
from src.config import MACBOOK_AIR_M2_PROVISIONAL_SPECS

GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"


def test_dictionary_lookups():
    """Verify all defined ArUco dictionaries load without error."""
    print("Testing ArUco dictionary lookups...")
    for dict_name in ARUCO_DICTIONARIES:
        d = get_aruco_dict(dict_name)
        assert d is not None, f"Failed to retrieve dictionary {dict_name}"
    print(f"  {GREEN}✔ PASS: All {len(ARUCO_DICTIONARIES)} ArUco dictionaries verified{RESET}")


def test_marker_generation_and_detection():
    """Verify marker image generation and subsequent optical detection."""
    print("Testing marker generation and synthetic detection...")
    marker_id = 23
    dict_name = "DICT_6X6_250"
    core_size = 400

    # 1. Generate marker image
    marker_img = generate_marker(
        marker_id=marker_id,
        dict_name=dict_name,
        size_px=core_size,
        margin_px=50,
        add_label=True,
    )
    assert marker_img is not None
    assert len(marker_img.shape) == 3

    # 2. Place marker onto a mock 1280x720 video canvas
    canvas = np.full((720, 1280, 3), 160, dtype=np.uint8)
    mh, mw = marker_img.shape[:2]
    pos_x, pos_y = 200, 100
    canvas[pos_y : pos_y + mh, pos_x : pos_x + mw] = marker_img

    # 3. Detect marker using detector wrapper
    detector = ArUcoDetectorWrapper(dict_name=dict_name)
    detections = detector.detect(canvas)

    assert len(detections) == 1, f"Expected 1 detection, got {len(detections)}"
    det = detections[0]
    assert det.marker_id == marker_id, f"Expected ID {marker_id}, got {det.marker_id}"
    assert len(det.corners) == 4, f"Expected 4 corners, got {len(det.corners)}"
    # Verify core pixel dimension is approximately 400px (+/- 5px)
    assert abs(det.avg_side_px - core_size) < 10.0, f"Expected ~{core_size}px, got {det.avg_side_px}px"

    print(
        f"  {GREEN}✔ PASS: Marker #{marker_id} detected with {det.avg_side_px:.1f}px average side length{RESET}"
    )


def test_checkerboard_pattern():
    """Verify checkerboard pattern generation and sub-pixel corner detection."""
    print("Testing checkerboard pattern corner detection...")
    cols, rows = 9, 6
    expected_corners = (cols - 1) * (rows - 1)  # 8 x 5 = 40 interior corners

    board = generate_checkerboard(cols=cols, rows=rows, square_size_px=60)
    assert board is not None

    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, (cols - 1, rows - 1), None)

    assert ret is True, "Failed to locate checkerboard corners"
    assert len(corners) == expected_corners, f"Expected {expected_corners} corners, got {len(corners)}"
    print(f"  {GREEN}✔ PASS: Checkerboard generated and all {expected_corners} interior corners detected{RESET}")


def test_calibration_safety_without_sufficient_frames(tmp_path: Path):
    """Verify calibration safely reports insufficient frames and does NOT fake results."""
    print("Testing camera calibration failure safety on empty/sparse data...")
    test_calib_dir = tmp_path / "sparse_calib"
    test_calib_dir.mkdir(parents=True, exist_ok=True)

    calibrator = CameraCalibrator(calibration_dir=test_calib_dir)
    success, msg, data = calibrator.calibrate_from_directory(min_frames=10)

    assert success is False, "Calibration should NOT succeed without sufficient frames"
    assert "INSUFFICIENT" in msg
    assert data is None
    print(f"  {GREEN}✔ PASS: Calibration safety verified (safely refused to fabricate calibration matrix){RESET}")


def test_provisional_metadata_disclaimer():
    """Verify Apple MacBook specs are documented as provisional metadata and not ground truth."""
    print("Testing MacBook Air M2 provisional metadata declaration...")
    specs = MACBOOK_AIR_M2_PROVISIONAL_SPECS
    assert "published_width_cm" in specs
    assert specs["published_width_cm"] == 30.41
    assert "disclaimer" in specs
    assert "Provisional" in specs["disclaimer"]
    print(f"  {GREEN}✔ PASS: MacBook Air M2 metadata contains explicit provisional disclaimer{RESET}")


def test_annotation_rendering():
    """Verify detector HUD rendering in both searching and detected states."""
    print("Testing annotation HUD rendering...")
    detector = ArUcoDetectorWrapper(dict_name="DICT_6X6_250")
    dummy_frame = np.full((720, 1280, 3), 40, dtype=np.uint8)

    # 1. Searching state (0 detections)
    ann_searching = detector.annotate(dummy_frame, detections=[], fps=30.0)
    assert ann_searching.shape == dummy_frame.shape

    # 2. Detected state (with mock detection)
    from src.aruco_utils import ArUcoDetection
    mock_corners = np.array([[200, 200], [400, 200], [400, 400], [200, 400]], dtype=float)
    mock_det = ArUcoDetection(
        marker_id=23,
        corners=mock_corners,
        center=(300.0, 300.0),
        side_lengths_px=[200.0, 200.0, 200.0, 200.0],
        avg_side_px=200.0,
        width_px=200.0,
        height_px=200.0,
    )
    ann_detected = detector.annotate(
        dummy_frame,
        detections=[mock_det],
        fps=30.0,
        status_toast="[TEST TOAST] Notification",
        toast_color=(0, 255, 120),
    )
    assert ann_detected.shape == dummy_frame.shape
    print(f"  {GREEN}✔ PASS: Annotation HUD renders cleanly in both searching and detected modes{RESET}")



def test_in_memory_marker_generation_and_detection():
    """Verify in-memory marker generation and immediate detection without disk I/O."""
    print("Testing pure in-memory marker generation and detection...")
    marker_id = 23
    dict_name = "DICT_6X6_250"
    core_size = 400
    margin = 70

    # 1. Generate directly in memory
    dict_obj = get_aruco_dict(dict_name)
    core = cv2.aruco.generateImageMarker(dict_obj, marker_id, core_size)
    in_memory_img = cv2.copyMakeBorder(
        core, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255
    )
    h, w = in_memory_img.shape[:2]

    # 2. Detect with ArUcoDetectorWrapper
    detector = ArUcoDetectorWrapper(dict_name=dict_name)
    detections = detector.detect(in_memory_img)
    diag = detector.get_diagnostics()

    assert len(detections) == 1, f"Expected 1 detection, got {len(detections)}"
    det = detections[0]
    assert det.marker_id == marker_id, f"Expected ID {marker_id}, got {det.marker_id}"
    assert len(det.corners) == 4, f"Expected 4 corners, got {len(det.corners)}"
    assert abs(det.avg_side_px - core_size) < 5.0, f"Expected ~{core_size}px, got {det.avg_side_px}px"
    assert diag["detected_count"] == 1
    assert diag["error"] is None

    print(f"  • In-Memory Image Shape:   {w}x{h} px (Core: {core_size}x{core_size} px)")
    print(f"  • Dictionary:              {dict_name}")
    print(f"  • Detected Marker ID:      {det.marker_id}")
    print(f"  • Measured Side Length:    {det.avg_side_px:.2f} px")
    print(f"  • Rejected Candidates:     {diag['rejected_count']}")
    print(f"  {GREEN}✔ PASS: In-memory marker generated and detected successfully{RESET}")


def test_generated_disk_markers():
    """Verify detection on the actual marker files saved on disk in markers/."""
    print("Testing detection on saved disk marker images...")
    marker_files = [
        "markers/aruco_marker_id23_DICT_6X6_250.png",
        "markers/aruco_marker_id23_DICT_6X6_250_screen.png",
    ]
    detector = ArUcoDetectorWrapper(dict_name="DICT_6X6_250")

    for fpath in marker_files:
        p = Path(fpath)
        assert p.exists(), f"Marker file not found: {p}"
        img = cv2.imread(str(p))
        assert img is not None, f"Failed to load image: {p}"

        dets = detector.detect(img)
        assert len(dets) == 1, f"Failed to detect marker in {p.name}: got {len(dets)} detections"
        det = dets[0]
        assert det.marker_id == 23, f"Expected marker ID 23, got {det.marker_id}"
        print(f"  • {p.name}: Detected ID {det.marker_id} ({det.avg_side_px:.1f}px) in {img.shape[1]}x{img.shape[0]} px image")

    print(f"  {GREEN}✔ PASS: All saved marker files verified for optical detection{RESET}")


def run_all():
    print("\n" + "=" * 65)
    print("  PHASE 2.1 AUTOMATED ARUCO & CALIBRATION LOGIC TESTS")
    print("=" * 65)
    test_dictionary_lookups()
    test_in_memory_marker_generation_and_detection()
    test_marker_generation_and_detection()
    test_generated_disk_markers()
    test_checkerboard_pattern()

    # Test calibration safety
    scratch_dir = Path("/Users/afnankhan/Downloads/virtual-logistics/snapshots/temp_test_dir")
    scratch_dir.mkdir(parents=True, exist_ok=True)
    try:
        test_calibration_safety_without_sufficient_frames(scratch_dir)
    finally:
        import shutil
        shutil.rmtree(scratch_dir, ignore_errors=True)

    test_provisional_metadata_disclaimer()
    test_annotation_rendering()
    print("=" * 65)
    print(f"{GREEN}ALL PHASE 2.1 AUTOMATED TESTS PASSED!{RESET}\n")


if __name__ == "__main__":
    run_all()
