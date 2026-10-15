#!/usr/bin/env python3
"""Phase 2.2: Live Laptop Length & Width Estimation Test.

Integrates YOLO laptop detection, ArUco reference marker extraction,
planar homography projection, and explicit coplanarity validation.

Measurements are reported strictly in PIXELS until an independently verified
physical marker size is provided and verified coplanar on the table plane.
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
from src.detector import YOLODetector, Detection
from src.aruco_utils import ArUcoDetectorWrapper, ARUCO_DICTIONARIES
from src.measurement import LaptopDimensionEstimator, LaptopMeasurement

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("laptop_measure_test")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 2.2: Live Laptop Length & Width Dimension Estimator"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0 for built-in FaceTime HD camera)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="YOLO model weights path (default: yolov8n.pt)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "mps"],
        help="Inference device: 'cpu' (default) or 'mps' (Metal)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.22,
        help="YOLO detection confidence threshold (default: 0.22 for top-down laptop views)",
    )
    parser.add_argument(
        "--dict",
        type=str,
        default="DICT_6X6_250",
        choices=list(ARUCO_DICTIONARIES.keys()),
        help="ArUco dictionary (default: DICT_6X6_250)",
    )
    parser.add_argument(
        "--marker-id",
        type=int,
        default=23,
        help="Target reference marker ID (default: 23)",
    )
    parser.add_argument(
        "--marker-size-cm",
        type=float,
        default=None,
        help="Physical verified marker side length in cm (optional; default: None/Uncalibrated)",
    )
    parser.add_argument(
        "--coplanar",
        action="store_true",
        help="Initial flag indicating marker and laptop are placed flat on the same table",
    )
    parser.add_argument(
        "--show-raw-yolo",
        action="store_true",
        default=True,
        help="Show raw YOLO detection bounding boxes on top of measurement HUD (toggleable via 'Y')",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Video capture width (default: 1280)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Video capture height (default: 720)",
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
        help="Optional max frames to run (0 = unlimited)",
    )
    return parser.parse_args()


def run_laptop_measurement(
    camera_index: int = 0,
    model_name: str = "yolov8n.pt",
    device: str = "cpu",
    conf_threshold: float = 0.22,
    dict_name: str = "DICT_6X6_250",
    target_marker_id: int = 23,
    physical_marker_cm: Optional[float] = None,
    initial_coplanar: bool = False,
    show_raw_yolo: bool = True,
    width: int = 1280,
    height: int = 720,
    headless: bool = False,
    max_frames: int = 0,
):
    print("\n" + "=" * 72)
    print("  VIRTUAL LOGISTICS — PHASE 2.2 LAPTOP DIMENSION ESTIMATOR")
    print(f"  Camera Index:       {camera_index}")
    print(f"  YOLO Model:         {model_name} on {device.upper()} (Initial Conf: {conf_threshold:.2f})")
    print(f"  ArUco Reference:    ID {target_marker_id} ({dict_name})")
    scale_label = f"{physical_marker_cm:.2f} cm (Verified Physical)" if physical_marker_cm else "None (Uncalibrated / Pixel Space)"
    print(f"  Marker Metric Size: {scale_label}")
    print(f"  Plane Coplanarity:  {'User Confirmed (Table)' if initial_coplanar else 'Unconfirmed (Safety Warning Active)'}")
    print(f"  Raw YOLO Overlay:   {'Enabled (Press Y to toggle)' if show_raw_yolo else 'Disabled'}")
    print("  Controls:           [Q] Quit | [S] Snapshot | [Space] Toggle Coplanar | [M] Device | [+/-] Conf | [Y] YOLO Overlay")
    print("=" * 72)
    print("  Policy: Strict separation of pixel observations and physical estimates.")
    print("          Apple manufacturer specs are NOT used to tune or force outputs.\n")

    # 1. Initialize Modules
    yolo_detector = YOLODetector(model_name=model_name, device=device)
    aruco_detector = ArUcoDetectorWrapper(dict_name=dict_name)
    estimator = LaptopDimensionEstimator(
        physical_marker_cm=physical_marker_cm,
        require_coplanar=True,
    )

    # 2. Initialize Camera
    camera = CameraManager(camera_index=camera_index, target_width=width, target_height=height)
    try:
        camera.start(warmup_frames=5)
    except CameraError as ce:
        logger.error(str(ce))
        return 1

    snapshot_dir = Path("snapshots")
    snapshot_dir.mkdir(exist_ok=True)

    window_name = f"Virtual Logistics — Phase 2.2 Laptop Estimator ({dict_name})"
    is_coplanar_confirmed = initial_coplanar
    current_conf = conf_threshold
    display_raw_yolo = show_raw_yolo

    # Headless mode execution
    if headless:
        logger.info("Headless test mode requested. Processing single frame...")
        ret, frame = camera.read_frame()
        if not ret or frame is None:
            logger.error("Failed to read camera frame in headless mode.")
            camera.release()
            return 1

        yolo_dets, _ = yolo_detector.detect(frame, confidence_threshold=current_conf)
        laptop_candidates = [d for d in yolo_dets if d.class_name == "laptop"]
        laptop_det = max(laptop_candidates, key=lambda d: (d.bbox[2]-d.bbox[0]) * (d.bbox[3]-d.bbox[1])) if laptop_candidates else None

        aruco_dets = aruco_detector.detect(frame)
        ref_marker = next((m for m in aruco_dets if m.marker_id == target_marker_id), None)
        if ref_marker is None and aruco_dets:
            ref_marker = aruco_dets[0]

        meas = estimator.estimate(
            frame,
            laptop_detection=laptop_det,
            marker_detection=ref_marker,
            is_coplanar_confirmed=is_coplanar_confirmed,
        )

        logger.info(f"Headless measurement status: {meas.validation_status}")
        logger.info(f"Laptop detected: {meas.detected} (length: {meas.length_px:.1f}px, width: {meas.width_px:.1f}px)")
        if meas.estimated_length_cm:
            logger.info(f"Metric estimate: {meas.estimated_length_cm:.2f}cm x {meas.estimated_width_cm:.2f}cm")

        ann = estimator.annotate(frame, meas, fps=30.0)
        out_path = snapshot_dir / "laptop_headless_test.jpg"
        cv2.imwrite(str(out_path), ann)
        logger.info(f"Saved headless snapshot to '{out_path}'.")
        camera.release()
        return 0

    # GUI Window Setup
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    except cv2.error as e:
        logger.warning(f"OpenCV GUI display window unavailable: {e}")
        camera.release()
        return 0

    fps_prev_time = time.perf_counter()
    fps = 0.0
    fps_frame_count = 0
    total_frames = 0
    seq_counter = 0

    prev_raw_key = -1
    last_action_times = {
        "snapshot": 0.0,
        "coplanar": 0.0,
        "device": 0.0,
        "conf": 0.0,
        "overlay": 0.0,
    }
    last_logged_status = None
    last_diag_log_time = 0.0

    logger.info("Measurement loop running. Focus window and press 'q' to quit.")

    try:
        while True:
            # Check window close
            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    logger.info("Window close event detected.")
                    break
            except Exception:
                pass

            ret, frame = camera.read_frame()
            if not ret or frame is None:
                logger.error("Failed to read frame from camera.")
                break

            total_frames += 1

            # 1. Run raw YOLO object detection before any filtering
            yolo_dets, yolo_lat = yolo_detector.detect(frame, confidence_threshold=current_conf)

            # 2. Select primary laptop candidate by bounding box area
            laptop_candidates = [d for d in yolo_dets if d.class_name == "laptop"]
            if laptop_candidates:
                laptop_det = max(laptop_candidates, key=lambda d: (d.bbox[2]-d.bbox[0]) * (d.bbox[3]-d.bbox[1]))
            else:
                laptop_det = None

            # 3. Run ArUco detection
            aruco_dets = aruco_detector.detect(frame)
            ref_marker = next((m for m in aruco_dets if m.marker_id == target_marker_id), None)
            if ref_marker is None and aruco_dets:
                ref_marker = aruco_dets[0]

            # 4. Compute measurement
            meas = estimator.estimate(
                frame,
                laptop_detection=laptop_det,
                marker_detection=ref_marker,
                is_coplanar_confirmed=is_coplanar_confirmed,
            )

            # 5. Diagnostic Logging (throttled every 2.5s)
            now = time.perf_counter()
            if meas.validation_status != last_logged_status or (now - last_diag_log_time >= 2.5):
                last_diag_log_time = now
                last_logged_status = meas.validation_status

                # Log raw YOLO classes and scores before filtering (Task 3)
                raw_summary = [f"{d.class_name}({d.confidence*100:.1f}%)" for d in yolo_dets]
                m_info = f"Marker #{meas.marker_id} ({meas.marker_avg_side_px:.1f}px)" if meas.marker_detected else "No marker"
                metric_info = (
                    f" | Metric: {meas.estimated_length_cm:.1f}cm x {meas.estimated_width_cm:.1f}cm"
                    if meas.estimated_length_cm
                    else ""
                )

                logger.info(
                    f"[STATUS: {meas.validation_status}] Laptop: {meas.length_px:.1f}px x {meas.width_px:.1f}px | "
                    f"Ref: {m_info}{metric_info} | Conf: {current_conf:.2f} | "
                    f"RAW YOLO ({len(yolo_dets)} found): {raw_summary if raw_summary else 'None'}"
                )

            # 6. Compute FPS
            fps_frame_count += 1
            dt = now - fps_prev_time
            if dt >= 0.4:
                fps = fps_frame_count / dt
                fps_frame_count = 0
                fps_prev_time = now

            # 7. Render Base Measurement Frame
            annotated_frame = estimator.annotate(frame, meas, fps=fps)

            # Draw marker boundary if marker present
            if ref_marker is not None:
                annotated_frame = aruco_detector.annotate(
                    annotated_frame, [ref_marker], target_id=target_marker_id, fps=fps
                )

            # 8. Temporary Diagnostic Overlay: Raw YOLO detections (Task 6)
            if display_raw_yolo:
                font = cv2.FONT_HERSHEY_SIMPLEX
                for det in yolo_dets:
                    x1, y1, x2, y2 = det.bbox
                    is_selected_laptop = (laptop_det is not None and det == laptop_det)
                    if is_selected_laptop:
                        if meas.is_stale:
                            box_color = (0, 160, 240)
                            prefix = f"[HELD STALE #{meas.stale_frame_count}]"
                        elif not meas.is_valid_boundary:
                            box_color = (0, 190, 255)
                            prefix = "[BOUNDARY UNSTABLE]"
                        else:
                            box_color = (0, 255, 120)
                            prefix = "[SELECTED LAPTOP]"
                        box_thick = 2
                    else:
                        box_color = (0, 180, 255)
                        prefix = "[RAW YOLO]"
                        box_thick = 1

                    # Draw dashed/thin raw YOLO bounding box
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, box_thick)

                    # Tag label: Class name and confidence
                    yolo_tag = f"{prefix} {det.class_name}: {det.confidence * 100:.1f}%"
                    (ytw, yth), _ = cv2.getTextSize(yolo_tag, font, 0.42, 1)
                    ty1 = max(12, y1 - 4)
                    cv2.rectangle(annotated_frame, (x1, ty1 - yth - 4), (x1 + ytw + 6, ty1 + 2), (18, 22, 26), -1)
                    cv2.rectangle(annotated_frame, (x1, ty1 - yth - 4), (x1 + ytw + 6, ty1 + 2), box_color, 1)
                    cv2.putText(annotated_frame, yolo_tag, (x1 + 3, ty1 - 2), font, 0.40, box_color, 1, cv2.LINE_AA)

                # Diagnostic badge in top-right corner
                h_f, w_f = annotated_frame.shape[:2]
                badge_text = f"RAW YOLO: ON ({len(yolo_dets)} objs) | Conf: {current_conf:.2f} [+/-]"
                (btw, bth), _ = cv2.getTextSize(badge_text, font, 0.40, 1)
                bx1 = w_f - btw - 20
                cv2.rectangle(annotated_frame, (bx1 - 6, 12), (w_f - 10, 12 + bth + 8), (14, 18, 22), -1)
                cv2.rectangle(annotated_frame, (bx1 - 6, 12), (w_f - 10, 12 + bth + 8), (0, 180, 255), 1)
                cv2.putText(annotated_frame, badge_text, (bx1, 12 + bth + 3), font, 0.40, (0, 220, 255), 1, cv2.LINE_AA)

            cv2.imshow(window_name, annotated_frame)

            # 9. Keyboard event polling
            raw_key = cv2.waitKeyEx(1)
            if raw_key == -1:
                prev_raw_key = -1
            else:
                key_byte = raw_key & 0xFF
                is_repeat = (raw_key == prev_raw_key)
                now_act = time.perf_counter()

                is_quit = raw_key in (27, ord("q"), ord("Q")) or key_byte in (27, ord("q"), ord("Q"))
                is_snap = raw_key in (ord("s"), ord("S")) or key_byte in (ord("s"), ord("S"))
                is_space = (raw_key == 32) or (key_byte == 32)
                is_device = raw_key in (ord("m"), ord("M")) or key_byte in (ord("m"), ord("M"))
                is_overlay_toggle = raw_key in (ord("y"), ord("Y")) or key_byte in (ord("y"), ord("Y"))
                is_conf_up = raw_key in (ord("+"), ord("="), 63232, 2490368) or key_byte in (ord("+"), ord("="))
                is_conf_down = raw_key in (ord("-"), ord("_"), 63233, 2621440) or key_byte in (ord("-"), ord("_"))

                if is_quit:
                    logger.info("Exit requested by user keypress ('q' / ESC).")
                    break

                elif is_snap:
                    if (not is_repeat) and (now_act - last_action_times["snapshot"] >= 0.40):
                        last_action_times["snapshot"] = now_act
                        seq_counter += 1
                        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                        snap_name = f"laptop_measure_{ts}_{seq_counter:03d}.jpg"
                        snap_path = snapshot_dir / snap_name
                        cv2.imwrite(str(snap_path), annotated_frame)
                        logger.info(f"Saved snapshot to '{snap_path.resolve()}'.")
                    prev_raw_key = raw_key

                elif is_space:
                    if (not is_repeat) and (now_act - last_action_times["coplanar"] >= 0.35):
                        last_action_times["coplanar"] = now_act
                        is_coplanar_confirmed = not is_coplanar_confirmed
                        state_str = "ENABLED (Confirmed Flat Table)" if is_coplanar_confirmed else "DISABLED (Safety Warning)"
                        logger.info(f"Coplanar user confirmation toggled: {state_str}")
                    prev_raw_key = raw_key

                elif is_device:
                    if (not is_repeat) and (now_act - last_action_times["device"] >= 0.35):
                        last_action_times["device"] = now_act
                        success, current_dev, dev_msg = yolo_detector.toggle_device()
                        logger.info(f"Device toggle: {dev_msg} (Current: {current_dev})")
                    prev_raw_key = raw_key

                elif is_overlay_toggle:
                    if (not is_repeat) and (now_act - last_action_times["overlay"] >= 0.30):
                        last_action_times["overlay"] = now_act
                        display_raw_yolo = not display_raw_yolo
                        logger.info(f"Raw YOLO overlay toggled: {'ON' if display_raw_yolo else 'OFF'}")
                    prev_raw_key = raw_key

                elif is_conf_up:
                    if (not is_repeat) and (now_act - last_action_times["conf"] >= 0.20):
                        last_action_times["conf"] = now_act
                        current_conf = min(0.95, round(current_conf + 0.05, 2))
                        logger.info(f"Confidence threshold increased: {current_conf:.2f}")
                    prev_raw_key = raw_key

                elif is_conf_down:
                    if (not is_repeat) and (now_act - last_action_times["conf"] >= 0.20):
                        last_action_times["conf"] = now_act
                        current_conf = max(0.05, round(current_conf - 0.05, 2))
                        logger.info(f"Confidence threshold decreased: {current_conf:.2f}")
                    prev_raw_key = raw_key
                else:
                    prev_raw_key = raw_key

            if max_frames > 0 and total_frames >= max_frames:
                logger.info(f"Reached max frames ({max_frames}). Exiting.")
                break

    except KeyboardInterrupt:
        logger.info("Process interrupted by user (Ctrl+C).")
    except Exception as e:
        logger.exception(f"Unexpected error during laptop measurement test: {e}")
        return 1
    finally:
        camera.release()
        cv2.destroyAllWindows()
        logger.info("Camera released and display windows closed.")

    return 0


if __name__ == "__main__":
    args = parse_args()
    sys.exit(
        run_laptop_measurement(
            camera_index=args.camera,
            model_name=args.model,
            device=args.device,
            conf_threshold=args.conf,
            dict_name=args.dict,
            target_marker_id=args.marker_id,
            physical_marker_cm=args.marker_size_cm,
            initial_coplanar=args.coplanar,
            width=args.width,
            height=args.height,
            headless=args.headless,
            max_frames=args.max_frames,
        )
    )
