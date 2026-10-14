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

    def start(self, warmup_frames: int = 5) -> cv2.VideoCapture:
        """Initialize and open the video capture stream."""
        logger.info(f"Opening camera at index {self.camera_index}...")

        # On macOS, try default backend first, fallback to AVFOUNDATION explicitly
        self.cap = cv2.VideoCapture(self.camera_index)

        if not self.cap.isOpened():
            logger.warning(
                f"Default backend failed for camera index {self.camera_index}. "
                "Attempting cv2.CAP_AVFOUNDATION backend..."
            )
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_AVFOUNDATION)

        if not self.cap.isOpened():
            self._raise_camera_failure(
                f"Unable to open camera index {self.camera_index}. "
                "Camera stream could not be established."
            )

        # Request target resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)

        # Warm up sensor and auto-exposure (crucial on MacBook FaceTime cameras)
        time.sleep(0.1)
        valid_frame = False
        for i in range(max(1, warmup_frames)):
            ret, frame = self.cap.read()
            if ret and frame is not None and frame.size > 0:
                valid_frame = True
            time.sleep(0.05)

        if not valid_frame:
            self._raise_camera_failure(
                f"Camera index {self.camera_index} opened, but failed to return valid video frames."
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
        ret, frame = self.cap.read()
        return ret, frame

    def release(self):
        """Safely release the camera and close display windows."""
        if self.cap is not None:
            logger.info("Releasing camera capture...")
            try:
                self.cap.release()
            except Exception as e:
                logger.warning(f"Error releasing camera: {e}")
            finally:
                self.cap = None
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
            f"      try running with `--camera 1` or `--camera 2`.\n"
            f"====================================================================\n"
        )
        logger.error(msg)
        raise CameraError(msg)

    @staticmethod
    def list_available_cameras(max_tested: int = 3) -> list[int]:
        """Probe connected camera indices without crashing."""
        available = []
        for idx in range(max_tested):
            test_cap = cv2.VideoCapture(idx)
            if test_cap.isOpened():
                ret, _ = test_cap.read()
                if ret:
                    available.append(idx)
                test_cap.release()
        return available
