"""Camera acquisition and management module for macOS Apple Silicon."""

import logging
import sys
import threading
import time
from typing import Optional, Tuple
import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraError(Exception):
    """Custom exception raised when camera fails to initialize or stream."""

    def __init__(self, message: str, summary: Optional[str] = None):
        super().__init__(message)
        self.summary = summary or message


class CameraManager:
    """Manages OpenCV VideoCapture lifecycle with macOS AVFoundation support and diagnostics."""

    def __init__(
        self,
        camera_index: int = 0,
        target_width: int = 1280,
        target_height: int = 720,
        destroy_windows: bool = True,
    ):
        self.camera_index = camera_index
        self.target_width = target_width
        self.target_height = target_height
        self.destroy_windows = destroy_windows
        self.cap: Optional[cv2.VideoCapture] = None
        self.backend_name: str = "UNKNOWN"
        self.last_error_reason: Optional[str] = None

    def _safe_release_cap(self):
        """Release any open VideoCapture handle without touching HighGUI windows."""
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception as e:
                logger.warning(f"Error releasing VideoCapture handle: {e}")
            finally:
                self.cap = None

    def _open_capture(self, use_avfoundation: bool) -> Tuple[Optional[cv2.VideoCapture], str]:
        """Open a single VideoCapture handle with the requested backend."""
        if sys.platform == "darwin" and use_avfoundation and hasattr(cv2, "CAP_AVFOUNDATION"):
            return cv2.VideoCapture(self.camera_index, cv2.CAP_AVFOUNDATION), "AVFOUNDATION"
        return cv2.VideoCapture(self.camera_index), "DEFAULT"

    def _try_acquire_and_warmup(
        self,
        use_avfoundation: bool,
        apply_resolution: bool,
        warmup_timeout_sec: float,
    ) -> Tuple[bool, str]:
        """Attempt to open the camera, read at least one valid frame, or release cleanly on failure."""
        cap, backend_name = self._open_capture(use_avfoundation=use_avfoundation)
        self.cap = cap
        self.backend_name = backend_name

        if not self.cap or not self.cap.isOpened():
            self._safe_release_cap()
            return False, (
                f"Unable to open camera index {self.camera_index} via {backend_name} "
                "(permission denied, device missing, or hardware busy)."
            )

        if apply_resolution:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)

        # Warm up sensor and auto-exposure (crucial on MacBook FaceTime and Continuity cameras)
        start_time = time.perf_counter()
        attempt = 0

        while (time.perf_counter() - start_time) < warmup_timeout_sec:
            ret, frame = self.cap.read()
            if ret and frame is not None and frame.size > 0:
                elapsed = time.perf_counter() - start_time
                logger.info(
                    f"Camera index {self.camera_index} ({backend_name}) ready in {elapsed:.2f}s (attempt {attempt})."
                )
                return True, ""
            attempt += 1
            time.sleep(0.06)

        self._safe_release_cap()
        mode_desc = f"{self.target_width}x{self.target_height}" if apply_resolution else "native resolution"
        return False, (
            f"Camera index {self.camera_index} opened via {backend_name} ({mode_desc}), "
            f"but read() returned no valid video frames within {warmup_timeout_sec:.1f}s."
        )

    def start(
        self,
        warmup_timeout_sec: float = 5.0,
        warmup_frames: Optional[int] = None,
        max_retries: int = 2,
        retry_delay_sec: float = 0.5,
    ) -> cv2.VideoCapture:
        """Initialize and open the video capture stream with macOS AVFoundation support and safe retries."""
        if warmup_frames is not None:
            warmup_timeout_sec = max(warmup_timeout_sec, float(warmup_frames) * 0.6)

        logger.info(f"Opening camera at index {self.camera_index}...")
        self._safe_release_cap()
        self.last_error_reason = None

        attempts = [
            (True, True),   # 1. AVFoundation at target resolution (1280x720)
            (True, False),  # 2. AVFoundation at native camera resolution
            (False, True),  # 3. Default backend fallback
        ] if sys.platform == "darwin" else [
            (False, True),
            (False, False),
        ]

        failure_reasons = []
        total_rounds = max(1, max_retries)

        for round_idx in range(total_rounds):
            for use_avf, apply_res in attempts:
                ok, reason = self._try_acquire_and_warmup(
                    use_avfoundation=use_avf,
                    apply_resolution=apply_res,
                    warmup_timeout_sec=warmup_timeout_sec,
                )
                if ok and self.cap is not None:
                    actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
                    logger.info(
                        f"Camera successfully started ({self.backend_name}). "
                        f"Resolution: {actual_w}x{actual_h} @ ~{actual_fps:.1f} FPS"
                    )
                    return self.cap

                failure_reasons.append(reason)
                logger.warning(
                    f"Camera init attempt failed (round {round_idx + 1}/{total_rounds}): {reason}"
                )

            if round_idx < total_rounds - 1:
                time.sleep(retry_delay_sec)

        self.release()
        summary = failure_reasons[-1] if failure_reasons else (
            f"Unable to initialize camera index {self.camera_index}."
        )
        self.last_error_reason = summary
        self._raise_camera_failure(summary)

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a single frame from the active stream and verify it is non-empty."""
        if self.cap is None or not self.cap.isOpened():
            return False, None
        try:
            ret, frame = self.cap.read()
            if not ret or frame is None or frame.size == 0:
                return False, None
            return True, frame
        except Exception as e:
            logger.warning(f"Error reading frame from camera index {self.camera_index}: {e}")
            return False, None

    def release(self):
        """Safely release the camera and allow OS media sessions to cleanly decouple."""
        if self.cap is not None:
            logger.info(f"Releasing camera capture (index {self.camera_index})...")
            self._safe_release_cap()
            # Allow OS AVFoundation daemon a moment to tear down capture buffers
            time.sleep(0.20)
        if self.destroy_windows and threading.current_thread() is threading.main_thread():
            cv2.destroyAllWindows()

    def _raise_camera_failure(self, details: str):
        """Construct detailed diagnostic error message for macOS users."""
        msg = (
            f"\n"
            f"====================================================================\n"
            f" [CAMERA INITIALIZATION FAILED]\n"
            f" {details}\n"
            f"--------------------------------------------------------------------\n"
            f" Troubleshooting for macOS:\n"
            f" 1. Camera Permissions: macOS restricts camera access per application.\n"
            f"    - Open: System Settings -> Privacy & Security -> Camera\n"
            f"    - Ensure your Terminal / IDE / Python app has camera permissions enabled.\n"
            f" 2. Hardware In-Use:\n"
            f"    - Check if another application (FaceTime, Zoom, Teams, Photo Booth,\n"
            f"      Chrome, etc.) is currently using the camera.\n"
            f" 3. Alternative Devices:\n"
            f"    - If you are using an external webcam or Continuity Camera (iPhone),\n"
            f"      try selecting the other camera source or '--camera 1'.\n"
            f"====================================================================\n"
        )
        logger.error(msg)
        raise CameraError(msg, summary=details)

    @staticmethod
    def list_available_cameras(max_tested: int = 3, warmup_sec: float = 1.5) -> list[int]:
        """Probe connected camera indices using brief frame warmup without crashing."""
        available = []
        for idx in range(max_tested):
            if sys.platform == "darwin" and hasattr(cv2, "CAP_AVFOUNDATION"):
                test_cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
            else:
                test_cap = cv2.VideoCapture(idx)
            try:
                if test_cap.isOpened():
                    deadline = time.perf_counter() + warmup_sec
                    while time.perf_counter() < deadline:
                        ret, frame = test_cap.read()
                        if ret and frame is not None and frame.size > 0:
                            available.append(idx)
                            break
                        time.sleep(0.05)
            finally:
                test_cap.release()
        return available
