"""Camera intrinsic calibration workflow using checkerboard images."""

import json
import logging
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraCalibrator:
    """Manages checkerboard corner detection, camera matrix computation, and distortion correction."""

    def __init__(
        self,
        chessboard_pattern: Tuple[int, int] = (8, 5),
        square_size_mm: float = 25.0,
        calibration_dir: Path = Path("calibration_frames"),
        output_file: Path = Path("calibration_data.json"),
    ):
        self.pattern_size = chessboard_pattern  # Interior corners (columns, rows)
        self.square_size_mm = square_size_mm
        self.calibration_dir = calibration_dir
        self.output_file = output_file

        # Criteria for corner sub-pixel refinement
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    def extract_corners_from_image(self, img: np.ndarray) -> Tuple[bool, Optional[np.ndarray]]:
        """Find interior checkerboard corners in a single image."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        ret, corners = cv2.findChessboardCorners(
            gray,
            self.pattern_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if ret and corners is not None:
            corners_subpix = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self.criteria)
            return True, corners_subpix
        return False, None

    def calibrate_from_directory(self, min_frames: int = 10) -> Tuple[bool, str, Optional[dict]]:
        """
        Calibrate camera intrinsics from stored images in calibration_dir.

        Returns:
            Tuple of (success: bool, status_message: str, calibration_dict: Optional[dict])
        """
        if not self.calibration_dir.exists():
            return False, f"Directory '{self.calibration_dir}' does not exist.", None

        image_files = sorted(
            list(self.calibration_dir.glob("*.jpg"))
            + list(self.calibration_dir.glob("*.png"))
        )

        if len(image_files) < min_frames:
            msg = (
                f"INSUFFICIENT FRAMES: Found {len(image_files)} calibration image(s) in "
                f"'{self.calibration_dir}'. Minimum {min_frames} diverse checkerboard frames "
                f"required for reliable intrinsic calibration."
            )
            logger.warning(msg)
            return False, msg, None

        # Prepare 3D object points (0,0,0), (1,0,0), (2,0,0) ...
        objp = np.zeros((self.pattern_size[0] * self.pattern_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0 : self.pattern_size[0], 0 : self.pattern_size[1]].T.reshape(-1, 2)
        objp = objp * (self.square_size_mm / 1000.0)  # Convert to meters

        obj_points: List[np.ndarray] = []
        img_points: List[np.ndarray] = []
        valid_count = 0
        img_shape = None

        logger.info(f"Processing {len(image_files)} candidate calibration frames...")
        for img_path in image_files:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            if img_shape is None:
                img_shape = frame.shape[:2]  # (h, w)

            ret, corners = self.extract_corners_from_image(frame)
            if ret and corners is not None:
                obj_points.append(objp)
                img_points.append(corners)
                valid_count += 1

        if valid_count < min_frames:
            msg = (
                f"INSUFFICIENT VALID DETECTIONS: Checkerboard corners detected in only "
                f"{valid_count} of {len(image_files)} images. Need at least {min_frames}."
            )
            logger.warning(msg)
            return False, msg, None

        logger.info(f"Computing camera intrinsics using {valid_count} validated frames...")
        h, w = img_shape
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            obj_points, img_points, (w, h), None, None
        )

        calib_data = {
            "reprojection_error": float(ret),
            "camera_matrix": mtx.tolist(),
            "distortion_coefficients": dist.tolist(),
            "image_width": int(w),
            "image_height": int(h),
            "valid_frames_count": valid_count,
            "calibrated_pattern": list(self.pattern_size),
        }

        with open(self.output_file, "w") as f:
            json.dump(calib_data, f, indent=2)

        msg = (
            f"CALIBRATION SUCCESSFUL: Calibrated from {valid_count} frames. "
            f"Reprojection RMS error: {ret:.4f} px. Saved to '{self.output_file}'."
        )
        logger.info(msg)
        return True, msg, calib_data

    def load_calibration(self) -> Optional[dict]:
        """Load stored calibration parameters if present."""
        if not self.output_file.exists():
            return None
        try:
            with open(self.output_file, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read '{self.output_file}': {e}")
            return None
