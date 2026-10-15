#!/usr/bin/env python3
"""Phase 2.1: Reference-Marker Detection and Camera-Calibration Preparation.

Runs real-time ArUco marker detection, sub-pixel corner extraction, and pixel-space
dimension reporting from the MacBook built-in webcam.

All measurements are reported strictly in PIXELS until a physical scale is verified.
"""

import argparse
import datetime
import logging
from pathlib import Path
import sys
import time
from typing import Optional, Tuple
import cv2
import numpy as np

from src.camera import CameraManager, CameraError
from src.aruco_utils import (
    ArUcoDetectorWrapper,
    get_aruco_dict,
    ARUCO_DICTIONARIES,
)
from src.config import MACBOOK_AIR_M2_PROVISIONAL_SPECS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("calibration_test")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 2.1: ArUco Marker Detection & Camera Calibration Test"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0 for built-in camera)",
    )
    parser.add_argument(
        "--dict",
        type=str,
        default="DICT_6X6_250",
        choices=list(ARUCO_DICTIONARIES.keys()),
        help="ArUco predefined dictionary (default: DICT_6X6_250)",
    )
    parser.add_argument(
        "--marker-id",
        type=int,
        default=23,
        help="Expected reference marker ID (default: 23)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Target video capture width (default: 1280)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Target video capture height (default: 720)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run 1-frame test without opening a GUI window",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional maximum frames to capture before auto-exiting (0 = unlimited / wait for 'q')",
    )
    return parser.parse_args()


def run_calibration_test(
    camera_index: int = 0,
    dict_name: str = "DICT_6X6_250",
    target_id: int = 23,
    width: int = 1280,
    height: int = 720,
    headless: bool = False,
    max_frames: int = 0,
):
    print("\n" + "=" * 70)
    print("  VIRTUAL LOGISTICS — PHASE 2.1 ARUCO & CALIBRATION PREPARATION")
    print(f"  Camera Index:     {camera_index}")
    print(f"  ArUco Dictionary: {dict_name}")
    print(f"  Target Marker ID: {target_id}")
    print(f"  Measurement Mode: STRICTLY PIXEL SPACE (Uncalibrated)")
    print("  Controls:         [Q] Quit | [S] Snapshot | [D] Toggle Dict | [C] Calib Frame")
    print("=" * 70)
    print(f"  Note: {MACBOOK_AIR_M2_PROVISIONAL_SPECS['disclaimer']}\n")

    # 1. Initialize ArUco Detector
    detector = ArUcoDetectorWrapper(dict_name=dict_name)

    # 2. Initialize Camera
    camera = CameraManager(camera_index=camera_index, target_width=width, target_height=height)
    try:
        camera.start(warmup_frames=5)
    except CameraError as ce:
        logger.error(str(ce))
        return 1

    snapshot_dir = Path("snapshots")
    snapshot_dir.mkdir(exist_ok=True)

    calib_dir = Path("calibration_frames")
    calib_dir.mkdir(exist_ok=True)

    window_name = f"Virtual Logistics — Phase 2.1 ArUco & Calibration Test ({dict_name})"

    # Handle headless test mode
    if headless:
        logger.info("Headless test mode requested. Capturing frame for verification...")
        ret, frame = camera.read_frame()
        if not ret or frame is None:
            logger.error("Failed to capture frame in headless mode.")
            camera.release()
            return 1

        detections = detector.detect(frame)
        logger.info(f"Headless test completed. Found {len(detections)} marker(s).")
        for d in detections:
            logger.info(
                f" - Marker #{d.marker_id} detected: {d.width_px:.1f}px (W) x {d.height_px:.1f}px (H) at center {d.center}"
            )

        annotated = detector.annotate(frame, detections, target_id=target_id, fps=30.0)
        out_path = snapshot_dir / "aruco_headless_smoke_test.jpg"
        cv2.imwrite(str(out_path), annotated)
        logger.info(f"Saved annotated test snapshot to '{out_path}'.")
        camera.release()
        return 0

    # Test GUI window capability
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    except cv2.error as e:
        logger.warning(f"OpenCV GUI display window unavailable: {e}")
        logger.info("Falling back to single-frame snapshot capture.")
        ret, frame = camera.read_frame()
        if ret and frame is not None:
            dets = detector.detect(frame)
            ann = detector.annotate(frame, dets, target_id=target_id)
            out_path = snapshot_dir / "aruco_fallback_snapshot.jpg"
            cv2.imwrite(str(out_path), ann)
            logger.info(f"Saved fallback frame to '{out_path}'.")
        camera.release()
        return 0

    fps_prev_time = time.perf_counter()
    fps = 0.0
    fps_frame_count = 0
    total_frames = 0
    seq_counter = 0

    # Key state-transition debouncing
    prev_raw_key = -1
    last_action_times = {
        "snapshot": 0.0,
        "dict": 0.0,
        "calib": 0.0,
    }

    # Available dicts for cycling
    cycle_dicts = ["DICT_6X6_250", "DICT_4X4_50", "DICT_5X5_100"]
    dict_cycle_idx = 0

    # Toast banner state
    toast_message = ""
    toast_expire_time = 0.0
    toast_color = (0, 255, 200)

    def set_toast(msg: str, color: Tuple[int, int, int] = (0, 255, 200), duration_sec: float = 2.0):
        nonlocal toast_message, toast_expire_time, toast_color
        toast_message = msg
        toast_expire_time = time.perf_counter() + duration_sec
        toast_color = color

    set_toast(f"Searching for ArUco Marker (ID: {target_id})", (0, 230, 255), 2.5)
    logger.info("ArUco calibration loop running. Focus OpenCV window and press 'q' to quit.")

    last_logged_found_state = None
    last_diag_log_time = 0.0

    try:
        while True:
            # Check window closed via OS window manager
            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    logger.info("Window close event detected via window manager.")
                    break
            except Exception:
                pass

            ret, frame = camera.read_frame()
            if not ret or frame is None:
                logger.error("Failed to read frame from camera. Exiting detection loop.")
                break

            total_frames += 1

            # Detect markers
            detections = detector.detect(frame)
            diag = detector.get_diagnostics()

            # Log status change or periodic diagnostics to terminal
            is_found = len(detections) > 0
            now = time.perf_counter()
            if is_found != last_logged_found_state or (not is_found and now - last_diag_log_time >= 3.0):
                last_diag_log_time = now
                if is_found:
                    first = detections[0]
                    logger.info(
                        f"[ARUCO FOUND] Marker #{first.marker_id} detected: "
                        f"{first.width_px:.1f}px x {first.height_px:.1f}px (avg: {first.avg_side_px:.1f}px) | "
                        f"Frame: {diag['frame_width']}x{diag['frame_height']} | Dict: {diag['dictionary']} | "
                        f"Total detected: {len(detections)}"
                    )
                else:
                    rej_info = f" | {diag['rejected_count']} candidate quad(s) rejected (check margin/glare/distance)" if diag['rejected_count'] > 0 else " | 0 candidate quads seen"
                    err_info = f" | Error: {diag['error']}" if diag['error'] else ""
                    logger.info(
                        f"[ARUCO SEARCHING] Frame: {diag['frame_width']}x{diag['frame_height']} | "
                        f"Dict: {diag['dictionary']} | Detected: 0{rej_info}{err_info}"
                    )
                last_logged_found_state = is_found

            # Compute smoothed FPS
            fps_frame_count += 1
            now = time.perf_counter()
            dt = now - fps_prev_time
            if dt >= 0.4:
                fps = fps_frame_count / dt
                fps_frame_count = 0
                fps_prev_time = now

            # Determine active toast
            active_toast = toast_message if now < toast_expire_time else None

            # Annotate frame
            annotated_frame = detector.annotate(
                frame,
                detections,
                target_id=target_id,
                fps=fps,
                status_toast=active_toast,
                toast_color=toast_color,
            )

            cv2.imshow(window_name, annotated_frame)

            # Poll keyboard event
            raw_key = cv2.waitKeyEx(1)

            if raw_key == -1:
                prev_raw_key = -1
            else:
                key_byte = raw_key & 0xFF
                char_str = repr(chr(key_byte)) if 32 <= key_byte <= 126 else "special"
                is_repeat = (raw_key == prev_raw_key)
                now_act = time.perf_counter()

                # Classify actions
                is_quit = raw_key in (27, ord("q"), ord("Q")) or key_byte in (27, ord("q"), ord("Q"))
                is_snapshot = raw_key in (ord("s"), ord("S")) or key_byte in (ord("s"), ord("S"))
                is_dict_toggle = raw_key in (ord("d"), ord("D")) or key_byte in (ord("d"), ord("D"))
                is_calib_frame = raw_key in (ord("c"), ord("C")) or key_byte in (ord("c"), ord("C"))

                if is_quit:
                    action_desc = "Quit"
                elif is_snapshot:
                    action_desc = "Save Snapshot"
                elif is_dict_toggle:
                    action_desc = "Toggle ArUco Dictionary"
                elif is_calib_frame:
                    action_desc = "Capture Calibration Frame"
                else:
                    action_desc = "Ignored (Unmapped Key)"

                logger.info(
                    f"[KEY EVENT] raw={raw_key} (hex: 0x{raw_key:X}) byte={key_byte} ({char_str}) -> {action_desc}"
                )

                if is_quit:
                    logger.info("Exit requested by user keypress ('q' / ESC).")
                    break

                elif is_snapshot:
                    if (not is_repeat) and (now_act - last_action_times["snapshot"] >= 0.40):
                        last_action_times["snapshot"] = now_act
                        seq_counter += 1
                        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                        snap_name = f"aruco_snapshot_{ts}_{seq_counter:03d}.jpg"
                        snap_path = snapshot_dir / snap_name
                        cv2.imwrite(str(snap_path), annotated_frame)
                        abs_path = snap_path.resolve()
                        count_info = f"{len(detections)} marker(s)" if len(detections) > 0 else "no marker"
                        logger.info(f"Saved snapshot to '{abs_path}' ({count_info}).")
                        set_toast(f"[SAVED] {snap_name}", (0, 255, 0), 2.5)
                    prev_raw_key = raw_key

                elif is_dict_toggle:
                    if (not is_repeat) and (now_act - last_action_times["dict"] >= 0.35):
                        last_action_times["dict"] = now_act
                        dict_cycle_idx = (dict_cycle_idx + 1) % len(cycle_dicts)
                        next_dict_name = cycle_dicts[dict_cycle_idx]
                        detector = ArUcoDetectorWrapper(dict_name=next_dict_name)
                        logger.info(f"ArUco dictionary switched to: {next_dict_name}")
                        set_toast(f"[DICT SWITCH] {next_dict_name}", (0, 230, 255), 2.0)
                        last_logged_found_state = None
                    prev_raw_key = raw_key

                elif is_calib_frame:
                    if (not is_repeat) and (now_act - last_action_times["calib"] >= 0.40):
                        last_action_times["calib"] = now_act
                        # Test if checkerboard is in view
                        gray_f = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        # Standard 9x6 board has (8, 5) interior corners
                        cb_ret, cb_corners = cv2.findChessboardCorners(gray_f, (8, 5), None)
                        if cb_ret:
                            calib_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                            calib_path = calib_dir / f"calib_{calib_ts}.jpg"
                            cv2.imwrite(str(calib_path), frame)
                            logger.info(f"[CALIBRATION FRAME SAVED] {calib_path.resolve()}")
                            set_toast(f"[CALIB SAVED] {calib_path.name}", (0, 255, 120), 2.5)
                        else:
                            logger.warning("Checkerboard pattern (8x5 interior corners) not detected in frame.")
                            set_toast("Checkerboard pattern not detected in frame", (0, 165, 255), 2.0)
                    prev_raw_key = raw_key
                else:
                    prev_raw_key = raw_key

            if max_frames > 0 and total_frames >= max_frames:
                logger.info(f"Reached specified max frames ({max_frames}). Exiting calibration test.")
                break

    except KeyboardInterrupt:
        logger.info("Process interrupted by user (Ctrl+C).")
    except Exception as e:
        logger.exception(f"Unexpected error during calibration test: {e}")
        return 1
    finally:
        camera.release()
        cv2.destroyAllWindows()
        logger.info("Camera released and display windows closed.")

    return 0


if __name__ == "__main__":
    args = parse_args()
    sys.exit(
        run_calibration_test(
            camera_index=args.camera,
            dict_name=args.dict,
            target_id=args.marker_id,
            width=args.width,
            height=args.height,
            headless=args.headless,
            max_frames=args.max_frames,
        )
    )
