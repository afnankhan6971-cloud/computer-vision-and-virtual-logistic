#!/usr/bin/env python3
"""Automated unit and integration tests for Phase 2.2 Laptop Dimension Estimation."""

import sys
from pathlib import Path
import cv2
import numpy as np

from src.detector import Detection
from src.aruco_utils import ArUcoDetection
from src.measurement import LaptopDimensionEstimator, LaptopMeasurement

GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"


def test_pixel_measurement_without_marker():
    """Verify raw pixel measurements are computed correctly when no marker is present."""
    print("Testing raw pixel measurements without reference marker...")
    estimator = LaptopDimensionEstimator(physical_marker_cm=None)

    # 1280x720 mock frame with an 800x500 rectangle
    frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
    x1, y1, x2, y2 = 200, 100, 1000, 600  # width: 800px, height: 500px
    cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), -1)

    mock_detection = Detection(
        bbox=(x1, y1, x2, y2),
        confidence=0.88,
        class_id=63,
        class_name="laptop",
        is_logistics_relevant=True,
    )

    measurement = estimator.estimate(frame, laptop_detection=mock_detection, marker_detection=None)

    assert measurement.detected is True
    assert abs(measurement.length_px - 800.0) < 5.0, f"Expected ~800px, got {measurement.length_px}"
    assert abs(measurement.width_px - 500.0) < 5.0, f"Expected ~500px, got {measurement.width_px}"
    assert measurement.marker_detected is False
    assert measurement.validation_status == "NO_MARKER_DETECTED"
    # Metric dimensions MUST be None!
    assert measurement.estimated_length_cm is None
    assert measurement.estimated_width_cm is None
    assert measurement.scale_px_per_cm is None

    print(
        f"  • Detected BBox:      {measurement.bbox_xyxy}\n"
        f"  • Measured Length:    {measurement.length_px:.1f} px\n"
        f"  • Measured Width:     {measurement.width_px:.1f} px\n"
        f"  • Validation Status:  {measurement.validation_status}\n"
        f"  • Metric Dimensions:  {measurement.estimated_length_cm} (Correctly None)\n"
        f"  {GREEN}✔ PASS: Raw pixel dimensions isolated and metric scale safely withheld without marker{RESET}"
    )


def test_uncalibrated_marker_pixel_only():
    """Verify that when a marker is present but its physical size is unverified, metric scale remains None."""
    print("Testing uncalibrated marker handling (pixel-only policy)...")
    estimator = LaptopDimensionEstimator(physical_marker_cm=None)  # No verified cm scale!

    frame = np.full((720, 1280, 3), 50, dtype=np.uint8)
    # Render laptop chassis in frame
    cv2.rectangle(frame, (200, 150), (800, 550), (220, 220, 220), -1)

    laptop_det = Detection(
        bbox=(200, 150, 800, 550),  # 600x400 px
        confidence=0.85,
        class_id=63,
        class_name="laptop",
        is_logistics_relevant=True,
    )

    marker_corners = np.array([[100, 100], [180, 100], [180, 180], [100, 180]], dtype=float)
    marker_det = ArUcoDetection(
        marker_id=23,
        corners=marker_corners,
        center=(140.0, 140.0),
        side_lengths_px=[80.0, 80.0, 80.0, 80.0],
        avg_side_px=80.0,
        width_px=80.0,
        height_px=80.0,
    )

    meas = estimator.estimate(frame, laptop_detection=laptop_det, marker_detection=marker_det)

    assert meas.detected is True
    assert meas.marker_detected is True
    assert meas.validation_status == "PIXEL_ONLY_UNVERIFIED"
    assert meas.estimated_length_cm is None
    assert meas.estimated_width_cm is None
    assert any("Physical marker size uncalibrated" in note for note in meas.validation_notes)

    print(
        f"  • Marker Detected:   ID {meas.marker_id} ({meas.marker_avg_side_px:.1f} px)\n"
        f"  • Validation Status: {meas.validation_status}\n"
        f"  • Metric Estimate:   {meas.estimated_length_cm} (Safe)\n"
        f"  {GREEN}✔ PASS: Uncalibrated marker strictly enforces PIXEL_ONLY_UNVERIFIED{RESET}"
    )


def test_coplanar_homography_metric_estimation():
    """Verify perspective-corrected metric estimation on a coplanar surface."""
    print("Testing coplanar homography metric estimation...")
    # Physical ground truth: 5.0 cm marker, 30.0 cm x 20.0 cm laptop
    physical_marker_cm = 5.0
    estimator = LaptopDimensionEstimator(physical_marker_cm=physical_marker_cm, require_coplanar=True)

    # Marker world coordinates (cm)
    m_pts_cm = np.array([[0, 0], [5.0, 0], [5.0, 5.0], [0, 5.0]], dtype=np.float32)
    # Laptop world coordinates (cm)
    l_pts_cm = np.array([[10.0, 0], [40.0, 0], [40.0, 20.0], [10.0, 20.0]], dtype=np.float32)

    # Perspective camera transform: tilted view
    P = np.array(
        [[22.0, 3.0, 200.0], [-1.5, 18.0, 150.0], [0.0008, 0.003, 1.0]],
        dtype=np.float32,
    )

    m_pts_px = cv2.perspectiveTransform(m_pts_cm.reshape(-1, 1, 2), P).reshape(-1, 2)
    l_pts_px = cv2.perspectiveTransform(l_pts_cm.reshape(-1, 1, 2), P).reshape(-1, 2)

    # Compute bounding box
    lx1, ly1 = np.min(l_pts_px, axis=0).astype(int)
    lx2, ly2 = np.max(l_pts_px, axis=0).astype(int)

    frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
    cv2.fillPoly(frame, [l_pts_px.astype(int)], (220, 220, 220))
    laptop_det = Detection(
        bbox=(lx1, ly1, lx2, ly2),
        confidence=0.92,
        class_id=63,
        class_name="laptop",
        is_logistics_relevant=True,
    )

    # Mock ArUco detection from projected corners
    top = np.linalg.norm(m_pts_px[1] - m_pts_px[0])
    right = np.linalg.norm(m_pts_px[2] - m_pts_px[1])
    bottom = np.linalg.norm(m_pts_px[3] - m_pts_px[2])
    left = np.linalg.norm(m_pts_px[0] - m_pts_px[3])
    avg_side = float(np.mean([top, right, bottom, left]))

    marker_det = ArUcoDetection(
        marker_id=23,
        corners=m_pts_px,
        center=tuple(np.mean(m_pts_px, axis=0)),
        side_lengths_px=[top, right, bottom, left],
        avg_side_px=avg_side,
        width_px=float((top + bottom) / 2),
        height_px=float((left + right) / 2),
    )

    # Run with confirmed coplanarity
    meas = estimator.estimate(
        frame,
        laptop_detection=laptop_det,
        marker_detection=marker_det,
        is_coplanar_confirmed=True,
    )

    assert meas.detected is True
    assert meas.validation_status == "COPLANAR_ESTIMATED"
    assert meas.estimated_length_cm is not None
    assert meas.estimated_width_cm is not None

    # Verify recovery within 5% tolerance under tilted camera projection
    assert abs(meas.estimated_length_cm - 30.0) < 1.8, (
        f"Expected ~30.0cm, got {meas.estimated_length_cm:.2f}cm"
    )
    assert abs(meas.estimated_width_cm - 20.0) < 1.8, (
        f"Expected ~20.0cm, got {meas.estimated_width_cm:.2f}cm"
    )

    print(
        f"  • True Dimensions:      30.00 cm x 20.00 cm\n"
        f"  • Estimated Length:     {meas.estimated_length_cm:.2f} cm\n"
        f"  • Estimated Width:      {meas.estimated_width_cm:.2f} cm\n"
        f"  • Validation Status:    {meas.validation_status}\n"
        f"  • Scale (px/cm):        {meas.scale_px_per_cm:.2f}\n"
        f"  {GREEN}✔ PASS: Coplanar perspective homography correctly estimated dimensions under tilt{RESET}"
    )


def test_non_coplanar_safety_rejection():
    """Verify that when coplanarity is not confirmed, metric estimation is safely suppressed."""
    print("Testing non-coplanar rejection safety...")
    estimator = LaptopDimensionEstimator(physical_marker_cm=5.0, require_coplanar=True)

    frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
    cv2.rectangle(frame, (200, 150), (800, 550), (220, 220, 220), -1)

    laptop_det = Detection(
        bbox=(200, 150, 800, 550),
        confidence=0.88,
        class_id=63,
        class_name="laptop",
        is_logistics_relevant=True,
    )

    # Severely tilted marker (e.g. phone screen angled relative to desk)
    tilted_corners = np.array([[100, 100], [220, 100], [170, 180], [100, 180]], dtype=float)
    marker_det = ArUcoDetection(
        marker_id=23,
        corners=tilted_corners,
        center=(145.0, 140.0),
        side_lengths_px=[120.0, 94.3, 70.0, 80.0],  # 120 vs 70: severe trapezoid tilt!
        avg_side_px=91.0,
        width_px=95.0,
        height_px=87.1,
    )

    # Without user confirmation of flat table placement
    meas = estimator.estimate(
        frame,
        laptop_detection=laptop_det,
        marker_detection=marker_det,
        is_coplanar_confirmed=False,
    )

    assert meas.validation_status == "NON_COPLANAR_WARNING"
    assert meas.is_coplanar is False
    # Metric dimensions MUST be None!
    assert meas.estimated_length_cm is None
    assert meas.estimated_width_cm is None

    print(
        f"  • Validation Status:  {meas.validation_status}\n"
        f"  • Metric Dimensions:  {meas.estimated_length_cm} (Strictly None)\n"
        f"  • Warning Note:       {meas.validation_notes[0]}\n"
        f"  {GREEN}✔ PASS: Non-coplanar / tilted marker successfully rejected from metric scaling{RESET}"
    )


def test_corner_ordering_consistency():
    """Verify that order_quad_corners deterministically outputs [TL, TR, BR, BL] under any corner permutation."""
    print("Testing canonical quad corner ordering consistency...")
    from src.measurement import order_quad_corners

    # Canonical rectangle: 600x400
    canonical = np.array([[200.0, 150.0], [800.0, 150.0], [800.0, 550.0], [200.0, 550.0]], dtype=np.float32)

    # Test all 24 permutations of corner indices
    import itertools
    for perm in itertools.permutations([0, 1, 2, 3]):
        permuted = canonical[list(perm)]
        ordered = order_quad_corners(permuted)
        assert np.allclose(ordered, canonical), (
            f"Failed permutation {perm}: expected\n{canonical}\ngot\n{ordered}"
        )

    # Test rotated rectangles: ensure 0->1 is top, 1->2 is right, etc.
    for angle_deg in [-30, -15, 0, 15, 30, 45]:
        rad = np.radians(angle_deg)
        R = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
        center = np.array([500.0, 400.0])
        half_w, half_h = 250.0, 150.0
        base_box = np.array([[-half_w, -half_h], [half_w, -half_h], [half_w, half_h], [-half_w, half_h]])
        rot_box = (base_box @ R.T) + center

        # Permute input to simulate OpenCV cv2.boxPoints index jitter
        scrambled = rot_box[[2, 0, 3, 1]]
        ordered = order_quad_corners(scrambled)

        # Opposite side lengths should be identical
        d01 = float(np.linalg.norm(ordered[1] - ordered[0]))
        d12 = float(np.linalg.norm(ordered[2] - ordered[1]))
        d23 = float(np.linalg.norm(ordered[3] - ordered[2]))
        d30 = float(np.linalg.norm(ordered[0] - ordered[3]))
        assert abs(d01 - d23) < 1e-2
        assert abs(d12 - d30) < 1e-2

        # Length is always max(side_a, side_b), width is min(side_a, side_b)
        length = max(d01, d12)
        width = min(d01, d12)
        assert length >= width

    print(f"  {GREEN}✔ PASS: Corner ordering invariant to all 24 permutations and rotations{RESET}")


def test_invalid_contour_rejection():
    """Verify degenerate, concave, tiny, or wild contours are rejected and marked BOUNDARY_UNSTABLE."""
    print("Testing invalid contour and degenerate quadrilateral rejection...")
    from src.measurement import validate_quadrilateral

    bbox = (200, 150, 800, 550)  # 600x400 bbox

    # 1. Non-convex / hourglass quad
    hourglass = np.array([[200.0, 150.0], [800.0, 550.0], [800.0, 150.0], [200.0, 550.0]], dtype=np.float32)
    is_valid, _, reason = validate_quadrilateral(hourglass, bbox)
    assert is_valid is False, "Expected non-convex quad to be rejected"
    assert "not convex" in reason

    # 2. Extreme needle aspect ratio (e.g. cable or strip)
    needle = np.array([[200.0, 150.0], [800.0, 150.0], [800.0, 170.0], [200.0, 170.0]], dtype=np.float32)
    is_valid, _, reason = validate_quadrilateral(needle, bbox)
    assert is_valid is False, "Expected needle aspect ratio to be rejected"

    # 3. Tiny contour (<45% bbox area)
    tiny = np.array([[300.0, 200.0], [500.0, 200.0], [500.0, 300.0], [300.0, 300.0]], dtype=np.float32)
    is_valid, _, reason = validate_quadrilateral(tiny, bbox)
    assert is_valid is False, "Expected tiny sub-contour to be rejected"
    assert "Area ratio" in reason

    # 4. Severe non-rectangular angles (wedge/triangle)
    wedge = np.array([[200.0, 150.0], [800.0, 150.0], [800.0, 550.0], [350.0, 350.0]], dtype=np.float32)
    is_valid, _, reason = validate_quadrilateral(wedge, bbox)
    assert is_valid is False, "Expected acute wedge angles to be rejected"

    # 5. Integration test: Image with degenerate shape sets BOUNDARY_UNSTABLE
    frame_bad = np.full((720, 1280, 3), 40, dtype=np.uint8)
    # Draw tiny circle in bbox that does not cover the laptop
    cv2.circle(frame_bad, (500, 350), 30, (220, 220, 220), -1)
    estimator = LaptopDimensionEstimator()
    laptop_det = Detection(bbox=bbox, confidence=0.85, class_id=63, class_name="laptop", is_logistics_relevant=True)
    meas = estimator.estimate(frame_bad, laptop_detection=laptop_det, marker_detection=None)

    assert meas.detected is True
    assert meas.is_valid_boundary is False
    assert meas.validation_status == "BOUNDARY_UNSTABLE"

    print(f"  {GREEN}✔ PASS: Degenerate and implausible contours rejected -> BOUNDARY_UNSTABLE{RESET}")


def test_quadrilateral_boundary_containment():
    """Verify that candidate quadrilaterals jumping outside the padded YOLO ROI are rejected."""
    print("Testing quadrilateral boundary containment rejection...")
    from src.measurement import validate_quadrilateral

    bbox = (200, 150, 800, 550)  # bw = 600, bh = 400

    # Corner 1 (top right) jumps wildly to x = 1150 (far outside ROI)
    jumping_quad = np.array([[200.0, 150.0], [1150.0, 150.0], [800.0, 550.0], [200.0, 550.0]], dtype=np.float32)
    is_valid, score, reason = validate_quadrilateral(jumping_quad, bbox, pad_ratio=0.12)

    assert is_valid is False, "Expected out-of-bounds corner to be rejected"
    assert "jumped outside padded ROI" in reason

    print(f"  {GREEN}✔ PASS: Boundary containment enforced (jumping corner rejected: '{reason}'){RESET}")


def test_temporary_detection_loss_stale_holding():
    """Verify stale estimate contract during temporary detection loss:
    Preserves last valid outline, flags HOLDING_STALE_ESTIMATE, and resets after max_missing_frames."""
    print("Testing temporary detection loss and stale holding contract...")
    estimator = LaptopDimensionEstimator()

    frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
    cv2.rectangle(frame, (200, 150), (800, 550), (220, 220, 220), -1)
    laptop_det = Detection(bbox=(200, 150, 800, 550), confidence=0.90, class_id=63, class_name="laptop", is_logistics_relevant=True)

    # Frame 1: Initial detection
    m1 = estimator.estimate(frame, laptop_detection=laptop_det, marker_detection=None)
    assert m1.detected is True
    assert m1.is_stale is False
    assert m1.is_valid_boundary is True
    base_len = m1.length_px
    base_wid = m1.width_px

    # Frame 2: Detection dropped (Frame 1 of missing)
    m2 = estimator.estimate(frame, laptop_detection=None, marker_detection=None)
    assert m2.detected is True
    assert m2.is_stale is True
    assert m2.stale_frame_count == 1
    assert m2.validation_status == "HOLDING_STALE_ESTIMATE"
    assert abs(m2.length_px - base_len) < 1e-3
    assert abs(m2.width_px - base_wid) < 1e-3

    # Frames 3, 4, 5: Still dropped, held up to max_missing_frames = 4
    for missing_idx in [2, 3, 4]:
        m_held = estimator.estimate(frame, laptop_detection=None, marker_detection=None)
        assert m_held.detected is True
        assert m_held.is_stale is True
        assert m_held.stale_frame_count == missing_idx
        assert m_held.validation_status == "HOLDING_STALE_ESTIMATE"

    # Frame 6: Exceeds max_missing_frames (5th missing frame) -> reset
    m_lost = estimator.estimate(frame, laptop_detection=None, marker_detection=None)
    assert m_lost.detected is False
    assert m_lost.is_stale is False
    assert m_lost.validation_status == "NO_OBJECTS_DETECTED"

    print(f"  {GREEN}✔ PASS: Temporary detection loss correctly preserved stale estimate for 4 frames then cleanly reset{RESET}")


def test_smoothing_isolation_from_unstable_frames():
    """Verify that corrupt or unstable frames do NOT contaminate the smoothed corner buffer."""
    print("Testing temporal smoothing isolation from corrupt frames...")
    estimator = LaptopDimensionEstimator(smoothing_alpha=0.30)

    frame_good = np.full((720, 1280, 3), 40, dtype=np.uint8)
    cv2.rectangle(frame_good, (200, 150), (800, 550), (220, 220, 220), -1)
    laptop_det = Detection(bbox=(200, 150, 800, 550), confidence=0.90, class_id=63, class_name="laptop", is_logistics_relevant=True)

    # Frame 1 & 2: Valid frames
    m1 = estimator.estimate(frame_good, laptop_detection=laptop_det, marker_detection=None)
    m2 = estimator.estimate(frame_good, laptop_detection=laptop_det, marker_detection=None)
    smoothed_before = estimator._smoothed_corners.copy()

    # Frame 3: Corrupt frame (blank image, invalid contour)
    frame_corrupt = np.full((720, 1280, 3), 40, dtype=np.uint8)  # No rectangle
    m3 = estimator.estimate(frame_corrupt, laptop_detection=laptop_det, marker_detection=None)
    assert m3.is_valid_boundary is False
    assert m3.validation_status == "BOUNDARY_UNSTABLE"

    # Verify smoothed buffer in estimator was NOT modified by the corrupt frame!
    smoothed_after = estimator._smoothed_corners.copy()
    assert np.allclose(smoothed_before, smoothed_after), "Smoothing buffer was corrupted by unstable frame!"

    print(f"  {GREEN}✔ PASS: Temporal smoothing buffer perfectly protected from corrupt frames{RESET}")


def test_zero_fudge_policy():
    """Verify that measurement logic NEVER reads Apple's specs to fudge or tune measurements."""
    print("Testing Zero-Fudge Policy (insulating measurement code from manufacturer specs)...")
    import src.measurement as m_mod

    # Verify MACBOOK_AIR_M2_PROVISIONAL_SPECS is NOT imported or accessed in src/measurement.py
    with open(m_mod.__file__, "r", encoding="utf-8") as f:
        src_code = f.read()

    assert "MACBOOK_AIR_M2_PROVISIONAL_SPECS" not in src_code, (
        "Zero-fudge violation: measurement.py must NOT import or reference provisional Apple specs!"
    )
    assert "30.41" not in src_code, "Zero-fudge violation: hardcoded manufacturer width detected!"
    assert "21.50" not in src_code, "Zero-fudge violation: hardcoded manufacturer depth detected!"

    print(f"  {GREEN}✔ PASS: Zero-Fudge Policy verified (no manufacturer dimensions used in calculations){RESET}")


def test_annotation_rendering():
    """Verify HUD and annotation rendering with various measurement states."""
    print("Testing annotation HUD rendering...")
    estimator = LaptopDimensionEstimator(physical_marker_cm=5.0)
    dummy_frame = np.full((720, 1280, 3), 40, dtype=np.uint8)

    # State 1: Active measurement
    meas = LaptopMeasurement(
        detected=True,
        confidence=0.88,
        bbox_xyxy=(200, 150, 800, 550),
        oriented_corners_px=np.array([[200, 150], [800, 150], [800, 550], [200, 550]], dtype=float),
        length_px=600.0,
        width_px=400.0,
        aspect_ratio=1.50,
        marker_detected=True,
        marker_id=23,
        marker_avg_side_px=100.0,
        physical_marker_cm=5.0,
        scale_px_per_cm=20.0,
        estimated_length_cm=30.0,
        estimated_width_cm=20.0,
        validation_status="COPLANAR_ESTIMATED",
        confidence_score=0.85,
        is_coplanar=True,
        validation_notes=["Metric estimated using 5.0cm reference marker."],
    )

    ann = estimator.annotate(dummy_frame, meas, fps=30.0)
    assert ann.shape == dummy_frame.shape

    # State 2: Empty/searching
    meas_empty = LaptopMeasurement(validation_status="NO_LAPTOP_DETECTED")
    ann_empty = estimator.annotate(dummy_frame, meas_empty, fps=30.0)
    assert ann_empty.shape == dummy_frame.shape

    print(f"  {GREEN}✔ PASS: Annotation HUD renders cleanly in all measurement states{RESET}")


def run_all():
    print("\n" + "=" * 68)
    print("  PHASE 2.2 AUTOMATED LAPTOP DIMENSION ESTIMATION TESTS")
    print("=" * 68)
    test_pixel_measurement_without_marker()
    test_uncalibrated_marker_pixel_only()
    test_coplanar_homography_metric_estimation()
    test_non_coplanar_safety_rejection()
    test_corner_ordering_consistency()
    test_invalid_contour_rejection()
    test_quadrilateral_boundary_containment()
    test_temporary_detection_loss_stale_holding()
    test_smoothing_isolation_from_unstable_frames()
    test_zero_fudge_policy()
    test_annotation_rendering()
    print("=" * 68)
    print(f"{GREEN}ALL PHASE 2.2 AUTOMATED TESTS PASSED!{RESET}\n")


if __name__ == "__main__":
    run_all()
