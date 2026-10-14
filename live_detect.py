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

    logger.info("Live detection loop running. Focus OpenCV window and press 'q' to quit.")

    try:
        while True:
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

            # Annotate frame
            annotated_frame = detector.annotate(
                frame,
                detections,
                fps=fps,
                latency_ms=latency_ms,
                conf_threshold=conf_threshold,
            )

            cv2.imshow(window_name, annotated_frame)

            key = cv2.waitKey(1) & 0xFF

            # [Q] or [ESC] -> Exit
            if key == ord("q") or key == 27:
                logger.info("Exit triggered by user.")
                break

            # [M] -> Toggle device between CPU and MPS
            elif key == ord("m") or key == ord("M"):
                new_dev = detector.toggle_device()
                logger.info(f"Active inference device toggled to: {new_dev.upper()}")

            # [+] or [=] -> Increase confidence threshold
            elif key == ord("+") or key == ord("="):
                conf_threshold = min(0.95, conf_threshold + 0.05)
                logger.info(f"Confidence threshold increased to: {conf_threshold:.2f}")

            # [-] or [_] -> Decrease confidence threshold
            elif key == ord("-") or key == ord("_"):
                conf_threshold = max(0.05, conf_threshold - 0.05)
                logger.info(f"Confidence threshold decreased to: {conf_threshold:.2f}")

            # [S] -> Save Snapshot
            elif key == ord("s") or key == ord("S"):
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                snap_path = snapshot_dir / f"snapshot_{ts}.jpg"
                cv2.imwrite(str(snap_path), annotated_frame)
                logger.info(
                    f"Saved snapshot to '{snap_path}' ({len(detections)} detections)."
                )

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
