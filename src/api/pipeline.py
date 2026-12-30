"""VisionLogix Central Pipeline Engine.

Thread-safe background worker orchestrating:
1. CameraManager acquisition (MacBook webcam & iPhone Continuity Camera)
2. YOLOv8 object detection
3. ArUco reference marker extraction
4. Phase 2.2 Laptop oriented boundary & planar dimension estimation
5. Real-time MJPEG stream generation & WebSocket telemetry broadcasting
6. Safe snapshot capture to disk
"""

import asyncio
from collections import deque
import datetime
import logging
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, AsyncGenerator, Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

from src.camera import CameraManager, CameraError
from src.config import AppConfig
from src.detector import YOLODetector, Detection
from src.aruco_utils import ArUcoDetectorWrapper, ArUcoDetection
from src.measurement import LaptopDimensionEstimator, LaptopMeasurement
from src.services.db_persistence import db_persistence, get_active_db_status

logger = logging.getLogger("visionlogix.pipeline")


class VisionLogixPipeline:
    """Singleton-style central controller for computer vision capture, inference, and streaming."""

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        initial_device: str = "cpu",
        initial_conf: float = 0.25,
        target_marker_id: int = 23,
    ):
        self._lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        # Camera & Hardware state
        self.config = AppConfig()
        self.camera_manager: Optional[CameraManager] = None
        self.active_source: str = "macbook"  # "macbook" (index 0) or "iphone" (index 1)
        self.active_device_index: int = 0
        self.active_backend: str = "NONE"
        self.is_running: bool = False
        self.has_received_frame: bool = False
        self.error_message: Optional[str] = None
        self.status_message: str = "PIPELINE_STANDBY"

        # Stream & telemetry metrics
        self.current_fps: float = 0.0
        self.resolution: Tuple[int, int] = (1280, 720)
        self.total_frames: int = 0
        self.last_frame_time: float = 0.0

        # Latest frame buffers (JPEG encoded and raw numpy)
        self.frame_seq: int = 0
        self.latest_raw_frame: Optional[np.ndarray] = None
        self.latest_annotated_frame: Optional[np.ndarray] = None
        self.latest_jpeg_bytes: Optional[bytes] = None

        # Detection & measurement results
        self.active_detections: List[Dict[str, Any]] = []
        self.detections_history: deque = deque(maxlen=60)
        self.latest_measurement: Dict[str, Any] = {
            "detected": False,
            "validation_status": "NO_OBJECTS_DETECTED",
            "length_px": 0.0,
            "width_px": 0.0,
            "aspect_ratio": 0.0,
            "estimated_length_cm": None,
            "estimated_width_cm": None,
            "is_valid_boundary": False,
            "is_stale": False,
            "is_coplanar": False,
            "validation_notes": [],
        }
        self.latest_marker: Dict[str, Any] = {
            "detected": False,
            "marker_id": None,
            "avg_side_px": None,
        }

        # Initialize core AI & CV engines once
        logger.info(f"Initializing YOLOv8 ({model_name} on {initial_device})...")
        self.yolo_detector = YOLODetector(model_name=model_name, device=initial_device)
        self.aruco_detector = ArUcoDetectorWrapper(dict_name="DICT_6X6_250")
        self.estimator = LaptopDimensionEstimator(physical_marker_cm=None, require_coplanar=True)

        self.conf_threshold: float = initial_conf
        self.target_marker_id: int = target_marker_id
        self.user_coplanar_confirmed: bool = False

        self.snapshot_dir = Path("snapshots")
        self.snapshot_dir.mkdir(exist_ok=True)
        self.snap_seq: int = 0

    # -------------------------------------------------------------------------
    # Camera Lifecycle Control (Idempotent & Thread-safe)
    # -------------------------------------------------------------------------

    def _resolve_device_index(self, source: str) -> int:
        """Map logical camera source name to OpenCV device index."""
        normalized = (source or "macbook").strip().lower()
        if normalized == "iphone":
            return 1
        return 0

    def _set_standby_jpeg(self, message: str):
        """Render and store a standby/diagnostic JPEG frame for MJPEG stream consumers."""
        with self._frame_lock:
            self.frame_seq += 1
            standby = self._render_standby_frame(message)
            ret, buf = cv2.imencode(".jpg", standby, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ret:
                self.latest_jpeg_bytes = buf.tobytes()

    def _start_internal(self, source: str) -> Tuple[bool, str]:
        """Internal camera start helper (must be called with self._lock held)."""
        normalized_source = (source or "macbook").strip().lower()
        if normalized_source not in ("macbook", "iphone"):
            err_str = f"Unsupported camera source '{source}'. Expected 'macbook' or 'iphone'."
            self.error_message = err_str
            self.status_message = "CAMERA_UNAVAILABLE"
            return False, err_str

        if self._worker_thread and not self._worker_thread.is_alive():
            self._worker_thread = None
            self.is_running = False

        if self.camera_manager:
            try:
                self.camera_manager.release()
            except Exception:
                pass
            self.camera_manager = None
            time.sleep(0.20)

        self.active_source = normalized_source
        dev_idx = self._resolve_device_index(normalized_source)
        self.active_device_index = dev_idx
        self.has_received_frame = False
        self.error_message = None
        self.status_message = "CAMERA_INITIALIZING"

        logger.info(f"Starting camera source '{normalized_source}' at index {dev_idx}...")
        self.camera_manager = CameraManager(
            camera_index=dev_idx,
            target_width=self.resolution[0],
            target_height=self.resolution[1],
            destroy_windows=False,
        )

        try:
            self.camera_manager.start(
                warmup_timeout_sec=self.config.camera_warmup_timeout_sec,
                max_retries=self.config.camera_init_retries,
                retry_delay_sec=self.config.camera_retry_delay_sec,
            )
            self.active_backend = self.camera_manager.backend_name
            self.error_message = None
        except CameraError as ce:
            reason = getattr(ce, "summary", None) or "Hardware device could not be acquired."
            err_str = (
                f"Failed to initialize camera '{normalized_source}' (device {dev_idx}): {reason} "
                "Verify macOS Camera permissions in System Settings -> Privacy & Security -> Camera "
                "and ensure no other app is locking the camera."
            )
            if normalized_source == "iphone":
                err_str += " For Continuity Camera, ensure your iPhone is unlocked, nearby, or connected via USB."
            self.is_running = False
            self.has_received_frame = False
            self.active_backend = "NONE"
            self.error_message = err_str
            self.status_message = "CAMERA_UNAVAILABLE"
            logger.error(err_str)
            if self.camera_manager:
                self.camera_manager.release()
                self.camera_manager = None
            self._set_standby_jpeg(f"CAMERA UNAVAILABLE ({normalized_source.upper()})")
            return False, err_str
        except Exception as e:
            err_str = f"Unexpected camera startup error on '{normalized_source}' (device {dev_idx}): {e}"
            self.is_running = False
            self.has_received_frame = False
            self.active_backend = "NONE"
            self.error_message = err_str
            self.status_message = "CAMERA_UNAVAILABLE"
            logger.exception(err_str)
            if self.camera_manager:
                self.camera_manager.release()
                self.camera_manager = None
            self._set_standby_jpeg(f"CAMERA ERROR ({normalized_source.upper()})")
            return False, err_str

        # Keep status as CAMERA_INITIALIZING until _worker_loop reads and encodes a valid frame.
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name=f"VisionLogixWorker-{normalized_source}",
            daemon=True,
        )
        self.is_running = True
        self._worker_thread.start()
        logger.info(
            f"VisionLogix pipeline worker started for source '{normalized_source}' "
            f"(backend={self.active_backend})."
        )
        return True, f"Camera '{normalized_source}' initialized via {self.active_backend}."

    def start(self, source: str = "macbook") -> Tuple[bool, str]:
        """Start the camera acquisition and inference loop.

        Args:
            source: 'macbook' or 'iphone'

        Returns:
            Tuple of (success: bool, message: str)
        """
        with self._lock:
            normalized_source = (source or "macbook").strip().lower()
            worker_alive = bool(self._worker_thread and self._worker_thread.is_alive())
            if self.is_running and worker_alive:
                if self.active_source == normalized_source:
                    return True, f"Camera already running on source '{normalized_source}'."
                logger.info(
                    f"Switching active camera source from '{self.active_source}' to '{normalized_source}'..."
                )
                self._stop_internal()
                # Give macOS AVFoundation 0.35s to unbind old device session
                time.sleep(0.35)
            elif self.is_running or self.camera_manager is not None or self._worker_thread is not None:
                # Clean up stale state from an exited worker before starting fresh
                self._stop_internal()

            return self._start_internal(normalized_source)

    def stop(self) -> Tuple[bool, str]:
        """Stop the camera and safely release all hardware handles."""
        with self._lock:
            if not self.is_running and self.camera_manager is None and self._worker_thread is None:
                self.status_message = "CAMERA_STOPPED"
                self.has_received_frame = False
                return True, "Camera is already stopped."
            self._stop_internal()
            return True, "Camera stopped and released."

    def restart(self, source: Optional[str] = None) -> Tuple[bool, str]:
        """Restart the current camera source or switch to a new source under lock."""
        with self._lock:
            target_source = (source or self.active_source or "macbook").strip().lower()
            logger.info(f"Restarting camera pipeline on source '{target_source}'...")
            self._stop_internal()
            # Give macOS AVFoundation 0.40s to cleanly unbind the previous capture session
            time.sleep(0.40)
            return self._start_internal(target_source)

    def _stop_internal(self):
        """Internal worker teardown helper (must be called with _lock held)."""
        logger.info("Signaling camera worker loop to stop...")
        self._stop_event.set()
        if (
            self._worker_thread
            and self._worker_thread.is_alive()
            and self._worker_thread is not threading.current_thread()
        ):
            self._worker_thread.join(timeout=3.0)
        self._worker_thread = None

        if self.camera_manager:
            try:
                self.camera_manager.release()
            except Exception as e:
                logger.warning(f"Error releasing camera manager: {e}")
            finally:
                self.camera_manager = None

        self.is_running = False
        self.has_received_frame = False
        self.active_backend = "NONE"
        self.status_message = "CAMERA_STOPPED"
        self.current_fps = 0.0
        self.active_detections = []
        self.estimator.reset_smoothing()

        self._set_standby_jpeg(f"CAMERA STOPPED ({self.active_source.upper()})")
        logger.info("Camera pipeline fully stopped and cleaned up.")

    # -------------------------------------------------------------------------
    # Background Capture & Inference Loop
    # -------------------------------------------------------------------------

    def _recover_camera_in_worker(self) -> bool:
        """Attempt safe in-place camera reopen if the live stream drops frames."""
        if self._stop_event.is_set():
            return False

        self.status_message = "CAMERA_RECOVERING"
        logger.warning(
            f"Attempting camera recovery for '{self.active_source}' (device {self.active_device_index})..."
        )
        if self.camera_manager:
            try:
                self.camera_manager.release()
            except Exception:
                pass
            self.camera_manager = None

        time.sleep(self.config.camera_retry_delay_sec)
        if self._stop_event.is_set():
            return False

        new_mgr = CameraManager(
            camera_index=self.active_device_index,
            target_width=self.resolution[0],
            target_height=self.resolution[1],
            destroy_windows=False,
        )
        try:
            new_mgr.start(
                warmup_timeout_sec=self.config.camera_warmup_timeout_sec,
                max_retries=1,
            )
            if self._stop_event.is_set():
                new_mgr.release()
                return False
            self.camera_manager = new_mgr
            self.active_backend = new_mgr.backend_name
            logger.info(f"Camera '{self.active_source}' recovered via {self.active_backend}.")
            return True
        except Exception as e:
            new_mgr.release()
            logger.warning(f"Camera recovery failed for '{self.active_source}': {e}")
            return False

    def _worker_loop(self):
        """Dedicated background thread capturing frames, running YOLO/ArUco, and rendering annotations."""
        fps_frame_count = 0
        fps_prev_time = time.perf_counter()
        consecutive_empty = 0
        recovery_attempts = 0

        while not self._stop_event.is_set():
            cam = self.camera_manager
            if not cam:
                break

            ret, frame = cam.read_frame()
            if not ret or frame is None or frame.size == 0:
                consecutive_empty += 1
                if consecutive_empty % 15 == 1:
                    logger.warning(
                        f"Camera read_frame returned empty frame ({consecutive_empty} consecutive). Retrying..."
                    )
                if consecutive_empty >= 25:  # ~1.25s of dropped frames
                    if recovery_attempts < self.config.camera_max_recovery_attempts:
                        recovery_attempts += 1
                        if self._recover_camera_in_worker():
                            consecutive_empty = 0
                            continue

                    logger.error(
                        f"Camera stream lost for '{self.active_source}'. Releasing handle and stopping worker..."
                    )
                    if self.camera_manager:
                        try:
                            self.camera_manager.release()
                        except Exception:
                            pass
                        self.camera_manager = None
                    self.is_running = False
                    self.has_received_frame = False
                    self.active_backend = "NONE"
                    self.current_fps = 0.0
                    self.active_detections = []
                    self.status_message = "CAMERA_DISCONNECTED"
                    self.error_message = (
                        f"Camera '{self.active_source}' (device {self.active_device_index}) stopped returning "
                        "frames and recovery failed. Check permissions or hardware connection."
                    )
                    self._set_standby_jpeg(f"CAMERA LOST ({self.active_source.upper()})")
                    break
                time.sleep(0.05)
                continue

            consecutive_empty = 0
            recovery_attempts = 0

            self.total_frames += 1
            now = time.perf_counter()

            # 1. Update FPS calculation
            fps_frame_count += 1
            dt = now - fps_prev_time
            if dt >= 0.50:
                self.current_fps = round(fps_frame_count / dt, 1)
                fps_frame_count = 0
                fps_prev_time = now

            # 2. YOLO Object Detection
            yolo_dets, yolo_lat = self.yolo_detector.detect(
                frame, confidence_threshold=self.conf_threshold
            )

            # Filter primary laptop detection by maximum area
            laptop_candidates = [d for d in yolo_dets if d.class_name == "laptop"]
            laptop_det = (
                max(laptop_candidates, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
                if laptop_candidates
                else None
            )

            # 3. ArUco Marker Detection
            aruco_dets = self.aruco_detector.detect(frame)
            ref_marker = next((m for m in aruco_dets if m.marker_id == self.target_marker_id), None)
            if ref_marker is None and aruco_dets:
                ref_marker = aruco_dets[0]

            # 4. Phase 2.2 Dimension Estimation
            meas = self.estimator.estimate(
                frame,
                laptop_detection=laptop_det,
                marker_detection=ref_marker,
                is_coplanar_confirmed=self.user_coplanar_confirmed,
            )

            # 5. Render live annotations on frame
            annotated = self.estimator.annotate(frame, meas, fps=self.current_fps)
            if ref_marker is not None:
                annotated = self.aruco_detector.annotate(
                    annotated, [ref_marker], target_id=self.target_marker_id, fps=self.current_fps
                )

            # 6. Draw clean YOLO bounding boxes for all detections
            font = cv2.FONT_HERSHEY_SIMPLEX
            active_list = []
            timestamp_str = datetime.datetime.now().strftime("%H:%M:%S")

            for det in yolo_dets:
                x1, y1, x2, y2 = det.bbox
                is_selected = (laptop_det is not None and det == laptop_det)
                box_color = (0, 255, 120) if is_selected else (0, 180, 255)
                box_thick = 2 if is_selected else 1

                cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, box_thick)
                label = f"{det.class_name} {det.confidence * 100:.1f}%"
                (tw, th), _ = cv2.getTextSize(label, font, 0.40, 1)
                ty1 = max(12, y1 - 4)
                cv2.rectangle(annotated, (x1, ty1 - th - 3), (x1 + tw + 6, ty1 + 2), (14, 18, 22), -1)
                cv2.rectangle(annotated, (x1, ty1 - th - 3), (x1 + tw + 6, ty1 + 2), box_color, 1)
                cv2.putText(annotated, label, (x1 + 3, ty1 - 2), font, 0.38, box_color, 1, cv2.LINE_AA)

                det_record = {
                    "id": f"{det.class_name}_{x1}_{y1}",
                    "class_name": det.class_name,
                    "confidence": round(float(det.confidence), 3),
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "timestamp": timestamp_str,
                    "is_selected_laptop": is_selected,
                    "measurement_status": meas.validation_status if is_selected else "DETECTED",
                }
                active_list.append(det_record)
                self.detections_history.append(det_record)

                # Non-blocking, throttled persistence (never blocks camera/YOLO loop)
                try:
                    db_persistence.record_detection_if_meaningful(
                        object_class=det.class_name,
                        confidence=float(det.confidence),
                        bounding_box=[int(x1), int(y1), int(x2), int(y2)],
                        model_name=self.yolo_detector.model_name,
                    )
                except Exception as db_exc:
                    logger.debug(f"Skipped detection DB log: {db_exc}")

            self.active_detections = active_list

            # 7. Update structured measurement dict for frontend
            self.latest_measurement = {
                "detected": bool(meas.detected),
                "confidence": round(float(meas.confidence), 3),
                "validation_status": meas.validation_status,
                "length_px": round(float(meas.length_px), 1),
                "width_px": round(float(meas.width_px), 1),
                "aspect_ratio": round(float(meas.aspect_ratio), 2),
                "estimated_length_cm": round(float(meas.estimated_length_cm), 2) if meas.estimated_length_cm else None,
                "estimated_width_cm": round(float(meas.estimated_width_cm), 2) if meas.estimated_width_cm else None,
                "is_valid_boundary": bool(meas.is_valid_boundary),
                "is_stale": bool(meas.is_stale),
                "stale_frame_count": int(meas.stale_frame_count),
                "is_coplanar": bool(meas.is_coplanar),
                "validation_notes": list(meas.validation_notes),
            }

            self.latest_marker = {
                "detected": bool(meas.marker_detected),
                "marker_id": int(meas.marker_id) if meas.marker_id is not None else None,
                "avg_side_px": round(float(meas.marker_avg_side_px), 1) if meas.marker_avg_side_px else None,
            }

            # 8. Encode to JPEG for real-time web streaming
            ret_enc, jpeg_buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ret_enc:
                with self._frame_lock:
                    self.frame_seq += 1
                    self.latest_raw_frame = frame
                    self.latest_annotated_frame = annotated
                    self.latest_jpeg_bytes = jpeg_buf.tobytes()
                if not self._stop_event.is_set():
                    self.has_received_frame = True
                    self.status_message = "CAMERA_ACTIVE"
                    self.error_message = None

            # Throttle slightly to avoid pegging CPU at excessive rates (>45 FPS)
            time.sleep(0.015)

    # -------------------------------------------------------------------------
    # Standby & Stream Generation
    # -------------------------------------------------------------------------

    def _render_standby_frame(self, message: str = "CAMERA STANDBY") -> np.ndarray:
        """Create a stylized dark-navy standby frame when camera is stopped."""
        w, h = self.resolution
        frame = np.full((h, w, 3), (18, 14, 11), dtype=np.uint8)  # Deep Navy (#0B0E12)
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Draw subtle grid lines
        for x in range(0, w, 60):
            cv2.line(frame, (x, 0), (x, h), (26, 20, 16), 1)
        for y in range(0, h, 60):
            cv2.line(frame, (0, y), (w, y), (26, 20, 16), 1)

        # Center card
        cx, cy = w // 2, h // 2
        card_w, card_h = 560, 220
        cv2.rectangle(frame, (cx - card_w // 2, cy - card_h // 2), (cx + card_w // 2, cy + card_h // 2), (24, 20, 16), -1)
        cv2.rectangle(frame, (cx - card_w // 2, cy - card_h // 2), (cx + card_w // 2, cy + card_h // 2), (0, 190, 255), 1)

        # Header badge
        cv2.putText(frame, "VISIONLOGIX  [STANDBY]", (cx - 160, cy - 50), font, 0.70, (0, 230, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, message, (cx - 200, cy - 10), font, 0.55, (220, 230, 240), 1, cv2.LINE_AA)
        cv2.putText(frame, "Click 'Start Camera' in the dashboard to begin live stream", (cx - 230, cy + 30), font, 0.44, (140, 160, 180), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Active Source: {self.active_source.upper()} (Device Index {self.active_device_index})", (cx - 180, cy + 70), font, 0.40, (0, 255, 120), 1, cv2.LINE_AA)

        return frame

    def frame_generator(self) -> Generator[bytes, None, None]:
        """Yield multipart MJPEG frames for HTTP video streaming response."""
        last_seq = -1
        while True:
            frame_bytes = None
            with self._frame_lock:
                current_seq = self.frame_seq
                if current_seq != last_seq and self.latest_jpeg_bytes is not None:
                    frame_bytes = self.latest_jpeg_bytes
                    last_seq = current_seq
                elif self.latest_jpeg_bytes is None and last_seq == -1:
                    # Render initial standby frame if camera not yet started
                    standby = self._render_standby_frame("CAMERA READY — AWAITING START")
                    ret, buf = cv2.imencode(".jpg", standby, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ret:
                        frame_bytes = buf.tobytes()
                        last_seq = 0

            if frame_bytes:
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(frame_bytes)).encode("ascii") + b"\r\n\r\n"
                )
                yield header + frame_bytes + b"\r\n"
                time.sleep(0.015)
            else:
                time.sleep(0.025)

    def get_latest_jpeg(self) -> Optional[bytes]:
        """Return the latest compressed JPEG bytes."""
        with self._frame_lock:
            if self.latest_jpeg_bytes is not None:
                return self.latest_jpeg_bytes
            standby = self._render_standby_frame("CAMERA READY — AWAITING START")
            ret, buf = cv2.imencode(".jpg", standby, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return buf.tobytes() if ret else None

    # -------------------------------------------------------------------------
    # Snapshot Capture & Gallery
    # -------------------------------------------------------------------------

    def capture_snapshot(self) -> Dict[str, Any]:
        """Capture the current annotated camera frame and save to the snapshots directory."""
        with self._frame_lock:
            if self.latest_annotated_frame is None:
                # Capture standby frame if camera is off
                frame_to_save = self._render_standby_frame("STANDBY CAPTURE")
            else:
                frame_to_save = self.latest_annotated_frame.copy()

        self.snap_seq += 1
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"visionlogix_snap_{ts}_{self.snap_seq:03d}.jpg"
        filepath = self.snapshot_dir / filename

        success = cv2.imwrite(str(filepath), frame_to_save)
        if not success:
            raise RuntimeError(f"OpenCV failed to write snapshot to '{filepath}'.")

        size_bytes = filepath.stat().st_size
        record = {
            "filename": filename,
            "absolute_path": str(filepath.resolve()),
            "relative_path": f"snapshots/{filename}",
            "size_bytes": size_bytes,
            "timestamp": datetime.datetime.now().isoformat(),
            "source": self.active_source,
            "detections_count": len(self.active_detections),
            "measurement_status": self.latest_measurement.get("validation_status", "UNKNOWN"),
        }
        try:
            db_persistence.record_snapshot_metadata(
                filename=filename,
                file_path=f"snapshots/{filename}",
                metadata={
                    "size_bytes": size_bytes,
                    "source": self.active_source,
                    "detections_count": len(self.active_detections),
                    "measurement_status": record["measurement_status"],
                    "timestamp": record["timestamp"],
                },
            )
        except Exception as db_exc:
            logger.debug(f"Skipped snapshot DB metadata log: {db_exc}")
        logger.info(f"Captured snapshot '{filename}' ({size_bytes} bytes).")
        return record

    def list_snapshots(self) -> List[Dict[str, Any]]:
        """List all valid snapshot files saved in the project's snapshots directory."""
        records = []
        if not self.snapshot_dir.exists():
            return records

        for p in sorted(self.snapshot_dir.glob("*.jpg"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                st = p.stat()
                records.append({
                    "filename": p.name,
                    "absolute_path": str(p.resolve()),
                    "relative_path": f"snapshots/{p.name}",
                    "size_bytes": st.st_size,
                    "modified_time": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(),
                })
            except Exception:
                continue
        return records

    # -------------------------------------------------------------------------
    # System & Camera Source Diagnostics
    # -------------------------------------------------------------------------

    def list_sources(self) -> List[Dict[str, Any]]:
        """Inspect available cameras on macOS and report real hardware connection status."""
        sources = [
            {
                "id": "macbook",
                "name": "MacBook Built-in Camera",
                "device_index": 0,
                "status": "AVAILABLE",
                "is_active": (self.active_source == "macbook" and self.is_running),
                "notes": "FaceTime HD Camera (AVFoundation index 0)",
            },
            {
                "id": "iphone",
                "name": "iPhone Camera (Continuity Camera)",
                "device_index": 1,
                "status": "SETUP_REQUIRED",
                "is_active": (self.active_source == "iphone" and self.is_running),
                "notes": "Requires iPhone nearby, unlocked, or USB connected on the same Apple ID",
            },
        ]

        # Probe system_profiler SPCameraDataType on macOS
        try:
            res = subprocess.run(
                ["system_profiler", "SPCameraDataType"],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            out = res.stdout.lower()
            if "iphone" in out:
                sources[1]["status"] = "CONNECTED"
                sources[1]["notes"] = "Apple Continuity Camera detected by macOS system profiler."
            else:
                sources[1]["status"] = "UNAVAILABLE"
                sources[1]["notes"] = "No iPhone Continuity Camera detected by macOS. Place unlocked iPhone near Mac."
        except Exception as e:
            logger.warning(f"Failed to probe system_profiler cameras: {e}")

        return sources

    # -------------------------------------------------------------------------
    # Telemetry State & Controls
    # -------------------------------------------------------------------------

    def set_confidence(self, conf: float) -> float:
        """Update YOLO confidence threshold [0.05, 0.95]."""
        self.conf_threshold = max(0.05, min(0.95, round(conf, 2)))
        logger.info(f"YOLO confidence threshold updated to {self.conf_threshold:.2f}")
        return self.conf_threshold

    def toggle_device(self) -> Tuple[bool, str, str]:
        """Toggle YOLO inference device between CPU and MPS."""
        return self.yolo_detector.toggle_device()

    def toggle_coplanar(self) -> bool:
        """Toggle user confirmation of planar table placement."""
        self.user_coplanar_confirmed = not self.user_coplanar_confirmed
        logger.info(f"User coplanar table confirmation toggled: {self.user_coplanar_confirmed}")
        return self.user_coplanar_confirmed

    def get_telemetry(self) -> Dict[str, Any]:
        """Return real-time telemetry dictionary for WebSocket & REST APIs."""
        return {
            "backend_online": True,
            "is_running": self.is_running,
            "has_received_frame": self.has_received_frame,
            "status_message": self.status_message,
            "active_source": self.active_source,
            "device_index": self.active_device_index,
            "camera_backend": self.active_backend,
            "fps": self.current_fps,
            "resolution": {"width": self.resolution[0], "height": self.resolution[1]},
            "yolo_device": self.yolo_detector.device.upper(),
            "confidence_threshold": self.conf_threshold,
            "total_frames": self.total_frames,
            "active_detections_count": len(self.active_detections),
            "detections": self.active_detections,
            "measurement": self.latest_measurement,
            "marker": self.latest_marker,
            "user_coplanar_confirmed": self.user_coplanar_confirmed,
            "error_message": self.error_message,
            "database": get_active_db_status(),
            "timestamp": datetime.datetime.now().isoformat(),
        }


# Global singleton pipeline instance
pipeline = VisionLogixPipeline()
