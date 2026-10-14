#!/usr/bin/env python3
"""Live Object Detection Prototype for Virtual Logistics Phase 1.

Runs real-time YOLO object detection from MacBook camera with Apple Silicon
compatibility, configurable confidence threshold, interactive device toggling
(CPU/MPS), and safe exit handling.
"""

import argparse
import datetime
import logging
from pathlib import Path
import sys
import time
from typing import Optional, Tuple
import cv2

from src.camera import CameraManager, CameraError
from src.config import AppConfig
from src.detector import YOLODetector, DetectorError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("live_detect")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 1: Real-Time Parcel & Object Detection Prototype"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Pretrained YOLO model weights (default: yolov8n.pt)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.40,
        help="Detection confidence threshold (default: 0.40)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IoU NMS threshold (default: 0.45)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "mps"],
        help="Inference device: 'cpu' (default, maximum stability) or 'mps' (Metal acceleration)",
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
        help="Run 1-frame inference test without opening a GUI window (for automated checks)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional maximum frames to capture before auto-exiting (0 = unlimited / wait for 'q')",
    )
    return parser.parse_args()


def run_live_detection(
    camera_index: int = 0,
    model_name: str = "yolov8n.pt",
    conf_threshold: float = 0.40,
    iou_threshold: float = 0.45,
    device: str = "cpu",
    width: int = 1280,
    height: int = 720,
    headless: bool = False,
    max_frames: int = 0,
):
    print("\n" + "=" * 68)
    print("  VIRTUAL LOGISTICS — PHASE 1 LIVE OBJECT DETECTION")
    print("  Model:    ", model_name)
    print("  Device:   ", device.upper())
    print("  Threshold:", f"{conf_threshold:.2f}")
    print("  Controls:  [Q] Quit | [M] Toggle CPU/MPS | [+/-] Conf | [S] Snapshot")
    print("=" * 68 + "\n")

    # 1. Initialize YOLO detector
    try:
        detector = YOLODetector(model_name=model_name, device=device)
    except DetectorError as de:
        logger.error(str(de))
        return 1

    # 2. Initialize Camera
    camera = CameraManager(camera_index=camera_index, target_width=width, target_height=height)
    try:
        camera.start(warmup_frames=5)
    except CameraError as ce:
        logger.error(str(ce))
        return 1

    snapshot_dir = Path("snapshots")
    snapshot_dir.mkdir(exist_ok=True)

    window_name = f"Virtual Logistics — Live Detection ({model_name})"

    # Handle headless test mode
    if headless:
        logger.info("Headless test mode requested. Capturing single frame for verification...")
        ret, frame = camera.read_frame()
        if not ret or frame is None:
            logger.error("Failed to capture frame in headless mode.")
            camera.release()
            return 1

        detections, latency = detector.detect(
            frame,
            confidence_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
        logger.info(
            f"Headless verification successful: {len(detections)} detections found in {latency:.1f}ms."
        )
        for d in detections:
            logger.info(f" - Found {d.class_name} with {d.confidence*100:.1f}% confidence at {d.bbox}")

        annotated = detector.annotate(
            frame,
            detections,
            fps=1000.0 / max(1.0, latency),
            latency_ms=latency,
            conf_threshold=conf_threshold,
        )
        out_path = snapshot_dir / "headless_smoke_test.jpg"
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
            dets, lat = detector.detect(frame, conf_threshold, iou_threshold)
            ann = detector.annotate(frame, dets, latency_ms=lat, conf_threshold=conf_threshold)
            out_path = snapshot_dir / "fallback_snapshot.jpg"
            cv2.imwrite(str(out_path), ann)
            logger.info(f"Captured and saved fallback frame to '{out_path}'.")
        camera.release()
        return 0

    fps_prev_time = time.perf_counter()
    fps = 0.0
    fps_frame_count = 0
    total_frames = 0
    seq_counter = 0

    # Key debouncing cooldowns (in seconds)
    last_action_times = {
        "device": 0.0,
        "snapshot": 0.0,
        "conf": 0.0,
    }
    COOLDOWN_DEVICE = 0.35
    COOLDOWN_SNAPSHOT = 0.40
    COOLDOWN_CONF = 0.12

    # On-screen toast banner state
    toast_message = ""
    toast_expire_time = 0.0
    toast_color = (0, 255, 200)

    def set_toast(msg: str, color: Tuple[int, int, int] = (0, 255, 200), duration_sec: float = 2.0):
        nonlocal toast_message, toast_expire_time, toast_color
        toast_message = msg
        toast_expire_time = time.perf_counter() + duration_sec
        toast_color = color

    # Initial welcome toast
    set_toast(f"Active Device: {detector.device.upper()} | Conf: {conf_threshold:.2f}", (0, 230, 255), 2.5)

    logger.info("Live detection loop running. Focus OpenCV window and press 'q' to quit.")

    try:
        while True:
            # Check if OpenCV window was closed via OS window manager (red 'X' button)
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

            # Run detection
            detections, latency_ms = detector.detect(
                frame,
                confidence_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            )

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
                fps=fps,
                latency_ms=latency_ms,
                conf_threshold=conf_threshold,
                status_toast=active_toast,
                toast_color=toast_color,
            )

            cv2.imshow(window_name, annotated_frame)

            # Poll keyboard event from active OpenCV window
            raw_key = cv2.waitKey(1)
            key = raw_key & 0xFF if raw_key != -1 else -1

            if key != -1:
                now_act = time.perf_counter()

                # [Q] or [ESC] -> Exit safely
                if key in (ord("q"), ord("Q"), 27):
                    logger.info("Exit triggered by user keypress ('q' / ESC).")
                    break

                # [M] -> Toggle device between CPU and MPS (with cooldown)
                elif key in (ord("m"), ord("M")):
                    if now_act - last_action_times["device"] >= COOLDOWN_DEVICE:
                        last_action_times["device"] = now_act
                        success, current_dev, status_msg = detector.toggle_device()
                        if success:
                            set_toast(f"[DEVICE] {status_msg}", (0, 255, 200), 2.0)
                        else:
                            set_toast(f"[DEVICE ERROR] {status_msg}", (0, 70, 255), 3.0)

                # [+] or [=] -> Increase confidence threshold (0.01 - 0.99)
                elif key in (ord("+"), ord("=")):
                    if now_act - last_action_times["conf"] >= COOLDOWN_CONF:
                        last_action_times["conf"] = now_act
                        new_conf = round(min(0.99, conf_threshold + 0.05), 2)
                        if new_conf != conf_threshold:
                            conf_threshold = new_conf
                            logger.info(f"Confidence threshold increased to: {conf_threshold:.2f}")
                            set_toast(f"[CONFIDENCE] Increased to {conf_threshold:.2f}", (0, 230, 255), 1.5)
                        else:
                            set_toast("[CONFIDENCE] Maximum limit reached (0.99)", (0, 165, 255), 1.5)

                # [-] or [_] -> Decrease confidence threshold (0.01 - 0.99)
                elif key in (ord("-"), ord("_")):
                    if now_act - last_action_times["conf"] >= COOLDOWN_CONF:
                        last_action_times["conf"] = now_act
                        new_conf = round(max(0.01, conf_threshold - 0.05), 2)
                        if new_conf != conf_threshold:
                            conf_threshold = new_conf
                            logger.info(f"Confidence threshold decreased to: {conf_threshold:.2f}")
                            set_toast(f"[CONFIDENCE] Decreased to {conf_threshold:.2f}", (0, 230, 255), 1.5)
                        else:
                            set_toast("[CONFIDENCE] Minimum limit reached (0.01)", (0, 165, 255), 1.5)

                # [S] -> Save Snapshot (with cooldown and unique timestamped filename)
                elif key in (ord("s"), ord("S")):
                    if now_act - last_action_times["snapshot"] >= COOLDOWN_SNAPSHOT:
                        last_action_times["snapshot"] = now_act
                        seq_counter += 1
                        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                        snap_name = f"snapshot_{ts}_{seq_counter:03d}.jpg"
                        snap_path = snapshot_dir / snap_name
                        cv2.imwrite(str(snap_path), annotated_frame)
                        abs_path = snap_path.resolve()
                        logger.info(
                            f"Saved snapshot to '{abs_path}' ({len(detections)} detections)."
                        )
                        set_toast(f"[SAVED] {snap_name}", (0, 255, 0), 2.5)

            if max_frames > 0 and total_frames >= max_frames:
                logger.info(f"Reached specified max frames ({max_frames}). Exiting live detection.")
                break

    except KeyboardInterrupt:
        logger.info("Detection loop interrupted by user (Ctrl+C).")
    except Exception as e:
        logger.exception(f"Unexpected error during detection loop: {e}")
        return 1
    finally:
        camera.release()
        cv2.destroyAllWindows()
        logger.info("Camera released and display windows closed.")

    return 0


if __name__ == "__main__":
    args = parse_args()
    sys.exit(
        run_live_detection(
            camera_index=args.camera,
            model_name=args.model,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            device=args.device,
            width=args.width,
            height=args.height,
            headless=args.headless,
            max_frames=args.max_frames,
        )
    )
