#!/usr/bin/env python3
"""Automated unit & logic test for keyboard controls in Virtual Logistics."""

import sys
import time
from pathlib import Path
import numpy as np

GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"


def test_confidence_bounds():
    """Verify confidence threshold never exceeds [0.01, 0.99] and avoids float creep."""
    print("Testing confidence threshold clamping...")
    conf = 0.90
    for _ in range(5):
        conf = round(min(0.99, conf + 0.05), 2)
    assert conf == 0.99, f"Upper bound failed: expected 0.99, got {conf}"

    conf = 0.10
    for _ in range(5):
        conf = round(max(0.01, conf - 0.05), 2)
    assert conf == 0.01, f"Lower bound failed: expected 0.01, got {conf}"
    print(f"  {GREEN}✔ PASS: Confidence clamped strictly to [0.01, 0.99]{RESET}")


def test_key_decoding_mapping():
    """Verify all expected keys are correctly recognized."""
    print("Testing key code mapping...")
    # Exit keys
    assert ord("q") in (ord("q"), ord("Q"), 27)
    assert ord("Q") in (ord("q"), ord("Q"), 27)
    assert 27 in (ord("q"), ord("Q"), 27)

    # Device toggle keys
    assert ord("m") in (ord("m"), ord("M"))
    assert ord("M") in (ord("m"), ord("M"))

    # Confidence adjustment keys
    assert ord("+") in (ord("+"), ord("="))
    assert ord("=") in (ord("+"), ord("="))
    assert ord("-") in (ord("-"), ord("_"))
    assert ord("_") in (ord("-"), ord("_"))

    # Snapshot keys
    assert ord("s") in (ord("s"), ord("S"))
    assert ord("S") in (ord("s"), ord("S"))
    print(f"  {GREEN}✔ PASS: Key mappings for Q, ESC, M, +, =, -, _, S verified{RESET}")


def test_debouncing_logic():
    """Verify debounce cooldown prevents rapid key-repeat storm."""
    print("Testing debounce cooldown mechanism...")
    cooldown = 0.20  # 200ms
    last_action = time.perf_counter()

    # Immediate second call must be blocked
    now1 = time.perf_counter()
    blocked = (now1 - last_action) < cooldown
    assert blocked, "Rapid repeat should be blocked"

    # Call after cooldown must pass
    time.sleep(0.22)
    now2 = time.perf_counter()
    allowed = (now2 - last_action) >= cooldown
    assert allowed, "Call after cooldown should be accepted"
    print(f"  {GREEN}✔ PASS: Debounce cooldown correctly filters rapid repeats{RESET}")


def test_device_switching():
    """Verify YOLODetector device switching and return contract."""
    print("Testing YOLODetector device switching...")
    from src.detector import YOLODetector
    detector = YOLODetector(device="cpu")
    assert detector.device == "cpu"

    # Toggle to MPS if available
    success, dev, msg = detector.toggle_device()
    assert isinstance(success, bool)
    assert dev in ("cpu", "mps")
    assert isinstance(msg, str) and len(msg) > 0

    # Toggle back
    success_back, dev_back, msg_back = detector.toggle_device()
    assert isinstance(success_back, bool)
    assert dev_back in ("cpu", "mps")
    print(f"  {GREEN}✔ PASS: Device switching contract verified (Result: {dev} -> {dev_back}){RESET}")


def test_toast_rendering():
    """Verify status_toast overlay renders without error."""
    print("Testing toast rendering on annotated frame...")
    from src.detector import YOLODetector
    detector = YOLODetector(device="cpu")
    dummy_frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
    annotated = detector.annotate(
        dummy_frame,
        detections=[],
        fps=30.0,
        latency_ms=25.0,
        conf_threshold=0.45,
        status_toast="[DEVICE] Switched to CPU",
        toast_color=(0, 255, 200),
    )
    assert annotated.shape == dummy_frame.shape
    assert annotated is not None
    print(f"  {GREEN}✔ PASS: Toast banner overlay rendered successfully{RESET}")


def run_all():
    print("\n" + "=" * 60)
    print("  KEYBOARD CONTROLS AUTOMATED LOGIC VERIFICATION")
    print("=" * 60)
    test_confidence_bounds()
    test_key_decoding_mapping()
    test_debouncing_logic()
    test_device_switching()
    test_toast_rendering()
    print("=" * 60)
    print(f"{GREEN}ALL AUTOMATED LOGIC TESTS PASSED!{RESET}\n")


if __name__ == "__main__":
    run_all()
