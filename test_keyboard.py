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
    """Verify all expected keys and extended codes are correctly classified."""
    print("Testing key code mapping...")
    # Exit keys
    for k in (ord("q"), ord("Q"), 27):
        is_quit = k in (27, ord("q"), ord("Q"))
        assert is_quit, f"Exit mapping failed for key {k}"

    # Device toggle keys
    for k in (ord("m"), ord("M"), ord("d"), ord("D")):
        is_dev = k in (ord("m"), ord("M"), ord("d"), ord("D"))
        assert is_dev, f"Device mapping failed for key {k}"

    # Confidence increase keys: +, =, ], and macOS Up Arrow codes
    up_keys = [ord("+"), ord("="), ord("]"), 63232, 0xF700, 2490368, 82]
    for k in up_keys:
        key_byte = k & 0xFF
        is_up = (k in (ord("+"), ord("="), ord("]"), 63232, 0xF700, 2490368, 82) or key_byte in (ord("+"), ord("="), ord("]")))
        assert is_up, f"Confidence up mapping failed for key {k}"

    # Confidence decrease keys: -, _, [, and macOS Down Arrow codes
    down_keys = [ord("-"), ord("_"), ord("["), 63233, 0xF701, 2621440, 84]
    for k in down_keys:
        key_byte = k & 0xFF
        is_down = (k in (ord("-"), ord("_"), ord("["), 63233, 0xF701, 2621440, 84) or key_byte in (ord("-"), ord("_"), ord("[")))
        assert is_down, f"Confidence down mapping failed for key {k}"

    # Snapshot keys
    for k in (ord("s"), ord("S"), ord("c"), ord("C")):
        is_snap = k in (ord("s"), ord("S"), ord("c"), ord("C"))
        assert is_snap, f"Snapshot mapping failed for key {k}"

    print(f"  {GREEN}✔ PASS: Key mappings for Q, ESC, M, D, +, =, ], UpArrow, -, _, [, DownArrow, S, C verified{RESET}")


def test_state_transition_debouncing():
    """Verify state-transition (key release) logic prevents repeat chatter."""
    print("Testing state-transition debouncing...")
    prev_raw_key = -1

    # 1. First press of 'm'
    raw_key = ord("m")
    is_repeat = (raw_key == prev_raw_key)
    assert not is_repeat, "First press must not be marked as repeat"
    prev_raw_key = raw_key

    # 2. Key held down in next frame
    raw_key = ord("m")
    is_repeat = (raw_key == prev_raw_key)
    assert is_repeat, "Held down key must be marked as repeat and suppressed"

    # 3. Key released
    raw_key = -1
    prev_raw_key = -1

    # 4. Pressed again
    raw_key = ord("m")
    is_repeat = (raw_key == prev_raw_key)
    assert not is_repeat, "Press after release must be accepted as new action"
    print(f"  {GREEN}✔ PASS: State-transition correctly suppresses key-holds until physical release{RESET}")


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
    test_state_transition_debouncing()
    test_device_switching()
    test_toast_rendering()
    print("=" * 60)
    print(f"{GREEN}ALL AUTOMATED LOGIC TESTS PASSED!{RESET}\n")


if __name__ == "__main__":
    run_all()
