"""ArUco reference marker generation, detection, and pixel-scale diagnostics for Phase 2.1."""

from dataclasses import dataclass
import logging
import math
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Predefined dictionary mapping
ARUCO_DICTIONARIES: Dict[str, int] = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_4X4_250": cv2.aruco.DICT_4X4_250,
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_5X5_250": cv2.aruco.DICT_5X5_250,
    "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
    "DICT_6X6_100": cv2.aruco.DICT_6X6_100,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
    "DICT_7X7_250": cv2.aruco.DICT_7X7_250,
}


def get_aruco_dict(dict_name: str = "DICT_6X6_250") -> cv2.aruco.Dictionary:
    """Retrieve OpenCV ArUco dictionary by name."""
    clean_name = dict_name.upper().strip()
    if clean_name not in ARUCO_DICTIONARIES:
        logger.warning(f"Unknown ArUco dictionary '{dict_name}'. Falling back to DICT_6X6_250.")
        clean_name = "DICT_6X6_250"
    dict_const = ARUCO_DICTIONARIES[clean_name]
    return cv2.aruco.getPredefinedDictionary(dict_const)


def generate_marker(
    marker_id: int = 23,
    dict_name: str = "DICT_6X6_250",
    size_px: int = 500,
    margin_px: int = 80,
    add_label: bool = True,
) -> np.ndarray:
    """
    Generate a printable ArUco marker image with a white quiet-zone border
    and verification metadata.

    Args:
        marker_id: ArUco identifier integer.
        dict_name: Name of predefined ArUco dictionary.
        size_px: Width and height of the black/white marker core.
        margin_px: Width of the white boundary margin (quiet zone).
        add_label: If True, renders verification metadata banner at the bottom.

    Returns:
        BGR image array ready for saving or printing.
    """
    dictionary = get_aruco_dict(dict_name)
    # Generate marker core (grayscale 0 or 255)
    marker_core = cv2.aruco.generateImageMarker(dictionary, marker_id, size_px)

    # Convert to BGR for annotation
    marker_bgr = cv2.cvtColor(marker_core, cv2.COLOR_GRAY2BGR)

    # Add white margin
    top_pad = margin_px
    bottom_pad = margin_px + (70 if add_label else 0)
    left_pad = margin_px
    right_pad = margin_px

    bordered = cv2.copyMakeBorder(
        marker_bgr,
        top_pad,
        bottom_pad,
        left_pad,
        right_pad,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )

    if add_label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        h, w = bordered.shape[:2]
        # Label Row 1: Dictionary & ID
        lbl_1 = f"ArUco Marker  ID: {marker_id}  |  Dictionary: {dict_name}"
        cv2.putText(bordered, lbl_1, (margin_px, h - 45), font, 0.46, (20, 20, 20), 1, cv2.LINE_AA)

        # Label Row 2: Verification disclaimer
        lbl_2 = "NOTE: Measure printed square with ruler to verify physical size before metric scale."
        cv2.putText(bordered, lbl_2, (margin_px, h - 22), font, 0.38, (80, 80, 80), 1, cv2.LINE_AA)

    return bordered


def generate_checkerboard(
    cols: int = 9,
    rows: int = 6,
    square_size_px: int = 70,
    margin_px: int = 50,
) -> np.ndarray:
    """
    Generate a printable checkerboard pattern for camera intrinsic calibration.

    Interior corners: (cols - 1) x (rows - 1) = 8 x 5.
    """
    board_w = cols * square_size_px
    board_h = rows * square_size_px

    # Create checkerboard pattern
    pattern = np.zeros((board_h, board_w), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                y1 = r * square_size_px
                y2 = (r + 1) * square_size_px
                x1 = c * square_size_px
                x2 = (c + 1) * square_size_px
                pattern[y1:y2, x1:x2] = 255

    bgr = cv2.cvtColor(pattern, cv2.COLOR_GRAY2BGR)

    # Add white margin with documentation
    total_h = board_h + margin_px * 2 + 50
    total_w = board_w + margin_px * 2

    canvas = np.full((total_h, total_w, 3), 255, dtype=np.uint8)
    canvas[margin_px : margin_px + board_h, margin_px : margin_px + board_w] = bgr

    font = cv2.FONT_HERSHEY_SIMPLEX
    lbl = f"Camera Calibration Pattern ({cols}x{rows} squares, {cols-1}x{rows-1} interior corners)"
    cv2.putText(canvas, lbl, (margin_px, total_h - 25), font, 0.45, (20, 20, 20), 1, cv2.LINE_AA)

    return canvas


@dataclass
class ArUcoDetection:
    """Represents a detected ArUco marker with corner geometry and pixel metrics."""
    marker_id: int
    corners: np.ndarray          # Shape (4, 2)
    center: Tuple[float, float]  # (cx, cy)
    side_lengths_px: List[float] # [top, right, bottom, left]
    avg_side_px: float
    width_px: float
    height_px: float


class ArUcoDetectorWrapper:
    """Encapsulates OpenCV 5.0 ArUco detection, geometry computation, and visual overlays."""

    def __init__(self, dict_name: str = "DICT_6X6_250"):
        self.dict_name = dict_name
        self.dictionary = get_aruco_dict(dict_name)
        self.parameters = cv2.aruco.DetectorParameters()

        # 1. Adaptive thresholding tuned for real-world webcam conditions (lighting gradients, screen backlight)
        self.parameters.adaptiveThreshWinSizeMin = 3
        self.parameters.adaptiveThreshWinSizeMax = 53
        self.parameters.adaptiveThreshWinSizeStep = 8
        self.parameters.adaptiveThreshConstant = 7.0

        # 2. Relaxed perimeter constraints for distant or small markers in high-res feeds
        self.parameters.minMarkerPerimeterRate = 0.02
        self.parameters.maxMarkerPerimeterRate = 4.0
        self.parameters.polygonalApproxAccuracyRate = 0.03
        self.parameters.minCornerDistanceRate = 0.05
        self.parameters.minDistanceToBorder = 3

        # 3. Sub-pixel corner refinement
        self.parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.parameters.cornerRefinementWinSize = 5
        self.parameters.cornerRefinementMaxIterations = 30
        self.parameters.cornerRefinementMinAccuracy = 0.05

        # 4. Error correction & bit extraction parameters
        self.parameters.errorCorrectionRate = 0.6
        self.parameters.maxErroneousBitsInBorderRate = 0.35
        self.parameters.perspectiveRemovePixelPerCell = 8
        self.parameters.detectInvertedMarker = False

        # Initialize detector
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, self.parameters)

        # Diagnostics state
        self.last_rejected_count: int = 0
        self.last_detection_count: int = 0
        self.last_detection_error: Optional[str] = None
        self.last_frame_shape: Optional[Tuple[int, ...]] = None

    def detect(self, frame: np.ndarray) -> List[ArUcoDetection]:
        """
        Detect ArUco markers in an input frame and compute pixel metrics.
        """
        if frame is None or frame.size == 0:
            self.last_detection_error = "Empty or invalid frame"
            self.last_detection_count = 0
            self.last_rejected_count = 0
            return []

        self.last_frame_shape = frame.shape
        self.last_detection_error = None

        try:
            # Robust grayscale conversion supporting 4-channel BGRA, 3-channel BGR, and 1-channel Grayscale
            if len(frame.shape) == 3:
                channels = frame.shape[2]
                if channels == 4:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
                elif channels == 3:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                else:
                    gray = frame
            else:
                gray = frame

            corners_list, ids, rejected = self.detector.detectMarkers(gray)
            self.last_rejected_count = len(rejected) if rejected is not None else 0
        except cv2.error as ce:
            self.last_detection_error = f"OpenCV error during detectMarkers: {ce}"
            logger.error(self.last_detection_error)
            self.last_detection_count = 0
            self.last_rejected_count = 0
            return []
        except Exception as e:
            self.last_detection_error = f"Unexpected error during detectMarkers: {e}"
            logger.error(self.last_detection_error)
            self.last_detection_count = 0
            self.last_rejected_count = 0
            return []

        detections: List[ArUcoDetection] = []
        if ids is None or len(ids) == 0:
            self.last_detection_count = 0
            return detections

        ids_flat = ids.flatten()
        for i, m_id in enumerate(ids_flat):
            # Corners for this marker: shape (4, 2)
            c = corners_list[i].reshape((4, 2))

            # Compute center
            cx = float(np.mean(c[:, 0]))
            cy = float(np.mean(c[:, 1]))

            # Side lengths in pixels (Euclidean distances):
            # Top: c0 -> c1, Right: c1 -> c2, Bottom: c2 -> c3, Left: c3 -> c0
            top = math.hypot(c[1, 0] - c[0, 0], c[1, 1] - c[0, 1])
            right = math.hypot(c[2, 0] - c[1, 0], c[2, 1] - c[1, 1])
            bottom = math.hypot(c[3, 0] - c[2, 0], c[3, 1] - c[2, 1])
            left = math.hypot(c[0, 0] - c[3, 0], c[0, 1] - c[3, 1])

            sides = [top, right, bottom, left]
            avg_side = float(np.mean(sides))
            w_px = float((top + bottom) / 2.0)
            h_px = float((left + right) / 2.0)

            detections.append(
                ArUcoDetection(
                    marker_id=int(m_id),
                    corners=c,
                    center=(cx, cy),
                    side_lengths_px=sides,
                    avg_side_px=avg_side,
                    width_px=w_px,
                    height_px=h_px,
                )
            )

        self.last_detection_count = len(detections)
        return detections

    def get_diagnostics(self) -> Dict[str, object]:
        """Return diagnostic metrics from the most recent detection run."""
        h, w = (self.last_frame_shape[:2]) if self.last_frame_shape else (0, 0)
        return {
            "frame_width": w,
            "frame_height": h,
            "dictionary": self.dict_name,
            "detected_count": self.last_detection_count,
            "rejected_count": self.last_rejected_count,
            "error": self.last_detection_error,
        }

    def annotate(
        self,
        frame: np.ndarray,
        detections: List[ArUcoDetection],
        target_id: Optional[int] = None,
        fps: Optional[float] = None,
        status_toast: Optional[str] = None,
        toast_color: Tuple[int, int, int] = (0, 255, 200),
    ) -> np.ndarray:
        """
        Draw ArUco boundaries, corner indices, pixel metrics, and diagnostic HUD.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Corner color palette (0: Red/TopLeft, 1: Green/TopRight, 2: Blue/BottomRight, 3: Yellow/BottomLeft)
        corner_colors = [
            (0, 0, 255),    # 0: Red (Anchor / Top-Left)
            (0, 255, 0),    # 1: Green
            (255, 120, 0),  # 2: Blue
            (0, 255, 255),  # 3: Yellow
        ]

        # Draw detected markers
        for det in detections:
            c = det.corners.astype(int)

            # Draw polygon perimeter (Cyan)
            cv2.polylines(annotated, [c], isClosed=True, color=(0, 255, 230), thickness=2, lineType=cv2.LINE_AA)

            # Draw corner dots and corner index labels
            for idx in range(4):
                pt = (int(c[idx, 0]), int(c[idx, 1]))
                cv2.circle(annotated, pt, 5, corner_colors[idx], -1, cv2.LINE_AA)
                cv2.circle(annotated, pt, 6, (255, 255, 255), 1, cv2.LINE_AA)

            # Draw center point
            center_pt = (int(det.center[0]), int(det.center[1]))
            cv2.circle(annotated, center_pt, 4, (0, 230, 255), -1, cv2.LINE_AA)

            # Tag label: Marker ID and pixel size
            label = f"ID: {det.marker_id}  [{det.avg_side_px:.1f} px]"
            (tw, th), _ = cv2.getTextSize(label, font, 0.52, 1)

            lx1 = c[0, 0]
            ly1 = max(10, c[0, 1] - 12)
            cv2.rectangle(annotated, (lx1 - 2, ly1 - th - 4), (lx1 + tw + 6, ly1 + 2), (18, 22, 26), -1)
            cv2.rectangle(annotated, (lx1 - 2, ly1 - th - 4), (lx1 + tw + 6, ly1 + 2), (0, 255, 230), 1)
            cv2.putText(annotated, label, (lx1 + 2, ly1 - 2), font, 0.50, (0, 255, 230), 1, cv2.LINE_AA)

        # ------------------ TOP-LEFT DIAGNOSTIC HUD ------------------
        hud_w, hud_h = 510, 130
        hud_overlay = annotated.copy()
        cv2.rectangle(hud_overlay, (10, 10), (10 + hud_w, 10 + hud_h), (14, 18, 22), -1)
        cv2.addWeighted(hud_overlay, 0.85, annotated, 0.15, 0, annotated)

        # Border color: Green if marker detected, Amber/Yellow if searching
        has_match = len(detections) > 0
        hud_border_color = (0, 255, 120) if has_match else (0, 190, 255)
        cv2.rectangle(annotated, (10, 10), (10 + hud_w, 10 + hud_h), hud_border_color, 2)

        # Row 1: Header
        cv2.putText(annotated, "VIRTUAL LOGISTICS [PHASE 2.1 - ARUCO TEST]", (20, 32), font, 0.52, (0, 230, 255), 2, cv2.LINE_AA)

        # Row 2: Status Badge
        if has_match:
            first = detections[0]
            status_text = f"STATUS: [ MARKER #{first.marker_id} DETECTED ] ({len(detections)} found)"
            cv2.putText(annotated, status_text, (20, 56), font, 0.50, (0, 255, 120), 2, cv2.LINE_AA)
            fps_val = f"| {fps:.1f} FPS" if fps is not None else "| -- FPS"
            cv2.putText(annotated, fps_val, (380, 56), font, 0.44, (190, 200, 210), 1, cv2.LINE_AA)

            # Row 3: Pixel Measurements
            dim_str = f"PIXEL SIZE: {first.width_px:.1f} px (W) x {first.height_px:.1f} px (H)  avg: {first.avg_side_px:.1f} px"
            cv2.putText(annotated, dim_str, (20, 80), font, 0.44, (0, 220, 255), 1, cv2.LINE_AA)
        else:
            srch_text = f"STATUS: [ SEARCHING ({self.dict_name}) | 0 DETECTED ]"
            cv2.putText(annotated, srch_text, (20, 56), font, 0.46, (0, 190, 255), 2, cv2.LINE_AA)

            if self.last_rejected_count > 0:
                guide_text = f"Candidates: {self.last_rejected_count} rejected (check quiet margin, glare, distance)"
                cv2.putText(annotated, guide_text, (20, 80), font, 0.40, (0, 165, 255), 1, cv2.LINE_AA)
            elif self.last_detection_error:
                err_text = f"ERROR: {self.last_detection_error[:50]}"
                cv2.putText(annotated, err_text, (20, 80), font, 0.40, (0, 0, 255), 1, cv2.LINE_AA)
            else:
                guide_text = "Show printable marker or phone screen (need white border around marker)"
                cv2.putText(annotated, guide_text, (20, 80), font, 0.40, (190, 200, 210), 1, cv2.LINE_AA)

        # Row 4: Mode & Physical Scale Disclaimer
        disc_text = "Mode: Uncalibrated (Pixel Space) | Metric Scale: Pending physical reference"
        cv2.putText(annotated, disc_text, (20, 104), font, 0.38, (140, 160, 175), 1, cv2.LINE_AA)

        # Row 5: Diagnostic metrics
        diag_text = (
            f"Frame: {w}x{h} | Dict: {self.dict_name} | "
            f"Detected: {len(detections)} | Candidates Rejected: {self.last_rejected_count}"
        )
        cv2.putText(annotated, diag_text, (20, 126), font, 0.36, (120, 135, 150), 1, cv2.LINE_AA)

        # Toast notification banner
        if status_toast:
            font_scale_t = 0.52
            (tw_t, th_t), _ = cv2.getTextSize(status_toast, font, font_scale_t, 2)
            tx1, ty1 = 10, 150
            tx2, ty2 = tx1 + tw_t + 24, ty1 + th_t + 16
            t_overlay = annotated.copy()
            cv2.rectangle(t_overlay, (tx1, ty1), (tx2, ty2), (16, 20, 24), -1)
            cv2.addWeighted(t_overlay, 0.88, annotated, 0.12, 0, annotated)
            cv2.rectangle(annotated, (tx1, ty1), (tx2, ty2), toast_color, 2)
            cv2.putText(annotated, status_toast, (tx1 + 12, ty1 + th_t + 6), font, font_scale_t, toast_color, 2, cv2.LINE_AA)

        # Controls bar at bottom
        bar_h = 30
        bar_overlay = annotated.copy()
        cv2.rectangle(bar_overlay, (0, h - bar_h), (w, h), (14, 17, 22), -1)
        cv2.addWeighted(bar_overlay, 0.85, annotated, 0.15, 0, annotated)
        ctrl_text = "Controls: [Q] Quit | [S] Snapshot | [D] Toggle Dict (6x6/4x4/5x5)"
        cv2.putText(annotated, ctrl_text, (15, h - 9), font, 0.46, (230, 235, 240), 1, cv2.LINE_AA)

        return annotated
