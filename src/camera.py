"""Camera acquisition and management module for macOS Apple Silicon."""

import logging
import sys
import time
from typing import Optional, Tuple
import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraError(Exception):
    """Custom exception raised when camera fails to initialize or stream."""
    pass


class CameraManager:
    """Manages OpenCV VideoCapture lifecycle with macOS AVFoundation support and diagnostics."""

    def __init__(self, camera_index: int = 0, target_width: int = 1280, target_height: int = 720):
        self.camera_index = camera_index
        self.target_width = target_width
        self.target_height = target_height
        self.cap: Optional[cv2.VideoCapture] = None

    def start(self, warmup_timeout_sec: float = 3.0) -> cv2.VideoCapture:
        """Initialize and open the video capture stream with macOS AVFoundation support."""
        logger.info(f"Opening camera at index {self.camera_index}...")

        # On macOS, prioritize AVFOUNDATION backend explicitly for fast, clean bindings
        if sys.platform == "darwin":
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_AVFOUNDATION)
            if not self.cap.isOpened():
                logger.warning(
                    f"AVFOUNDATION backend failed for camera index {self.camera_index}. "
                    "Falling back to default backend..."
                )
                self.cap = cv2.VideoCapture(self.camera_index)
        else:
            self.cap = cv2.VideoCapture(self.camera_index)

        if not self.cap or not self.cap.isOpened():
            self._raise_camera_failure(
                f"Unable to open camera index {self.camera_index}. "
                "Hardware device could not be acquired."
            )

        # Request target resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)

        # Warm up sensor and auto-exposure (crucial on MacBook FaceTime and Continuity cameras)
        # Instead of failing after a fixed small count, poll until first valid frame or timeout
        start_time = time.perf_counter()
        valid_frame = False
        attempt = 0

        while (time.perf_counter() - start_time) < warmup_timeout_sec:
            ret, frame = self.cap.read()
            if ret and frame is not None and frame.size > 0:
                valid_frame = True
                elapsed = time.perf_counter() - start_time
                logger.info(
                    f"Camera index {self.camera_index} ready in {elapsed:.2f}s (attempt {attempt})."
                )
                break
            attempt += 1
            time.sleep(0.06)

        if not valid_frame:
            self.release()
            self._raise_camera_failure(
                f"Camera index {self.camera_index} opened, but failed to return valid video frames within {warmup_timeout_sec}s."
            )

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        logger.info(f"Camera successfully started. Resolution: {actual_w}x{actual_h} @ ~{actual_fps:.1f} FPS")

        return self.cap

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a single frame from the active stream."""
        if self.cap is None or not self.cap.isOpened():
            return False, None
        try:
            ret, frame = self.cap.read()
            return ret, frame
        except Exception as e:
            logger.warning(f"Error reading frame from camera index {self.camera_index}: {e}")
            return False, None

    def release(self):
        """Safely release the camera and allow OS media sessions to cleanly decouple."""
        if self.cap is not None:
            logger.info(f"Releasing camera capture (index {self.camera_index})...")
            try:
                self.cap.release()
            except Exception as e:
                logger.warning(f"Error releasing camera: {e}")
            finally:
                self.cap = None
                # Allow OS AVFoundation daemon a moment to tear down capture buffers
                time.sleep(0.20)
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
            f"    - Ensure your Terminal / IDE has camera permissions enabled.\n"
            f" 2. Hardware In-Use:\n"
            f"    - Check if another application (FaceTime, Zoom, Teams, Photo Booth,\n"
            f"      Chrome, etc.) is currently using the camera.\n"
            f" 3. Alternative Devices:\n"
            f"    - If you are using an external webcam or Continuity Camera (iPhone),\n"
            f"      try running with '--camera 1' or '--camera 2'.\n"
            f"====================================================================\n"
        )
        logger.error(msg)
        raise CameraError(msg)

    @staticmethod
    def list_available_cameras(max_tested: int = 3) -> list[int]:
        """Probe connected camera indices without crashing."""
        available = []
        for idx in range(max_tested):
            if sys.platform == "darwin":
                test_cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
            else:
                test_cap = cv2.VideoCapture(idx)
            if test_cap.isOpened():
                ret, _ = test_cap.read()
                if ret:
                    available.append(idx)
                test_cap.release()
        return available
