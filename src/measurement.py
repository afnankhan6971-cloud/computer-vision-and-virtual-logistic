"""Phase 2.2: Laptop Length and Width Estimation with Planar Reference Constraints.

Computes oriented bounding boxes, pixel metrics, plane-coplanarity diagnostics,
and optional metric estimations based on ArUco reference markers.

IMPORTANT CONSTRAINTS:
1. Raw pixel dimensions (length_px, width_px) are strictly separated from metric dimensions.
2. If marker scale is not physically verified or planes are not coplanar, metric fields remain None.
3. Apple's published hardware specs are NEVER used as ground truth or to tune camera outputs.
"""

from dataclasses import dataclass, field
import logging
import math
from typing import List, Optional, Tuple
import cv2
import numpy as np

from src.detector import Detection
from src.aruco_utils import ArUcoDetection

logger = logging.getLogger(__name__)


def order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """
    Deterministically order 4 quadrilateral corners in canonical clockwise order:
    [0: Top-Left, 1: Top-Right, 2: Bottom-Right, 3: Bottom-Left].

    Works invariantly across all permutations, orientations, and OpenCV versions.
    Prevents temporal smoothing from averaging opposite corners.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    cx = float(np.mean(pts[:, 0]))
    cy = float(np.mean(pts[:, 1]))

    # In image coordinates (Y increases downward), atan2(y - cy, x - cx)
    # sweeps clockwise from -pi to +pi.
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    sort_idx = np.argsort(angles)
    pts_sorted = pts[sort_idx]

    # Anchor index 0 to Top-Left: the vertex minimizing (x + y)
    sums = pts_sorted[:, 0] + pts_sorted[:, 1]
    tl_idx = int(np.argmin(sums))
    return np.roll(pts_sorted, -tl_idx, axis=0)


def validate_quadrilateral(
    corners: np.ndarray,
    bbox: Tuple[int, int, int, int],
    pad_ratio: float = 0.12,
) -> Tuple[bool, float, str]:
    """
    Strictly validate candidate quadrilateral against physical and geometric plausibility.

    Checks:
    1. Boundary Containment: All 4 corners within padded YOLO bounding box.
    2. Convexity: Quadrilateral must be convex.
    3. Area Coverage: Must cover 45% - 120% of the YOLO bounding box area.
    4. Aspect Ratio: Must fall within plausible laptop range [1.10, 2.60].
    5. Opposite Side Symmetry: Opposite sides must have ratio <= 1.35.
    6. Orthogonality: All 4 internal angles between 60° and 120°.

    Returns:
        Tuple of (is_valid: bool, quality_score: float, reason: str)
    """
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    bbox_area = float(bw * bh)

    # 1. Check ROI containment (corners cannot jump outside padded detection region)
    px1 = x1 - pad_ratio * bw
    py1 = y1 - pad_ratio * bh
    px2 = x2 + pad_ratio * bw
    py2 = y2 + pad_ratio * bh

    for pt in corners:
        if not (px1 <= pt[0] <= px2 and py1 <= pt[1] <= py2):
            return False, 0.0, f"Corner ({pt[0]:.0f}, {pt[1]:.0f}) jumped outside padded ROI"

    # 2. Convexity
    cnt = corners.astype(np.int32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(cnt):
        return False, 0.0, "Quadrilateral is not convex"

    # 3. Area coverage
    quad_area = cv2.contourArea(cnt)
    area_ratio = quad_area / max(bbox_area, 1.0)
    if not (0.45 <= area_ratio <= 1.20):
        return False, 0.0, f"Area ratio {area_ratio:.2f} outside plausible range [0.45, 1.20]"

    # 4. Side lengths and aspect ratio
    sides = [float(np.linalg.norm(corners[(i + 1) % 4] - corners[i])) for i in range(4)]
    side_a = (sides[0] + sides[2]) / 2.0
    side_b = (sides[1] + sides[3]) / 2.0
    length_px = max(side_a, side_b)
    width_px = min(side_a, side_b)
    aspect = length_px / max(width_px, 1e-6)
    if not (1.10 <= aspect <= 2.60):
        return False, 0.0, f"Aspect ratio {aspect:.2f} outside plausible range [1.10, 2.60]"

    # 5. Opposite side symmetry
    opp1 = max(sides[0], sides[2]) / max(min(sides[0], sides[2]), 1e-6)
    opp2 = max(sides[1], sides[3]) / max(min(sides[1], sides[3]), 1e-6)
    if opp1 > 1.35 or opp2 > 1.35:
        return False, 0.0, f"Opposite sides non-symmetric (ratios: {opp1:.2f}, {opp2:.2f})"

    # 6. Internal Angles (Orthogonality)
    angles = []
    for i in range(4):
        v1 = corners[(i - 1) % 4] - corners[i]
        v2 = corners[(i + 1) % 4] - corners[i]
        cos_ang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        ang = math.degrees(math.acos(np.clip(cos_ang, -1.0, 1.0)))
        angles.append(ang)
        if not (60.0 <= ang <= 120.0):
            return False, 0.0, f"Internal angle {i} ({ang:.1f}°) outside rectangular range [60°, 120°]"

    # Quality score [0.0 - 1.0] favoring ~85% fill and 90° angles
    area_score = max(0.0, 1.0 - abs(area_ratio - 0.85))
    ortho_score = max(0.0, 1.0 - sum(abs(a - 90.0) for a in angles) / (4.0 * 30.0))
    score = 0.60 * area_score + 0.40 * ortho_score

    return True, score, f"Plausible quadrilateral (score: {score:.2f}, aspect: {aspect:.2f})"


@dataclass
class LaptopMeasurement:
    """Structured measurement output with explicit validation status and confidence metrics."""

    # 1. Detection state
    detected: bool = False
    confidence: float = 0.0
    bbox_xyxy: Tuple[int, int, int, int] = (0, 0, 0, 0)
    oriented_corners_px: np.ndarray = field(default_factory=lambda: np.zeros((4, 2), dtype=np.float32))
    is_valid_boundary: bool = False
    is_stale: bool = False
    stale_frame_count: int = 0

    # 2. Raw Pixel Observations (Ground truth from image sensor)
    length_px: float = 0.0
    width_px: float = 0.0
    aspect_ratio: float = 0.0

    # 3. Reference Marker Observation
    marker_detected: bool = False
    marker_id: Optional[int] = None
    marker_avg_side_px: Optional[float] = None
    marker_corners_px: Optional[np.ndarray] = None

    # 4. Physical Reference & Metric Scale (Strictly conditional)
    physical_marker_cm: Optional[float] = None
    scale_px_per_cm: Optional[float] = None
    estimated_length_cm: Optional[float] = None
    estimated_width_cm: Optional[float] = None

    # 5. Validation & Confidence Model
    validation_status: str = "NO_LAPTOP_DETECTED"
    confidence_score: float = 0.0
    is_coplanar: bool = False
    validation_notes: List[str] = field(default_factory=list)


class LaptopDimensionEstimator:
    """Estimates laptop oriented bounding boxes and physical dimensions under planar constraints."""

    def __init__(
        self,
        physical_marker_cm: Optional[float] = None,
        require_coplanar: bool = True,
        smoothing_alpha: float = 0.35,
    ):
        """
        Args:
            physical_marker_cm: Verified physical marker side length in cm (None if unverified).
            require_coplanar: If True, refuses to compute cm dimensions unless coplanarity is confirmed.
            smoothing_alpha: EMA smoothing weight for pixel measurements (0.0 to 1.0).
        """
        self.physical_marker_cm = physical_marker_cm
        self.require_coplanar = require_coplanar
        self.smoothing_alpha = smoothing_alpha

        # EMA smoothing state (updated ONLY on geometrically valid quadrilaterals)
        self._smoothed_length_px: Optional[float] = None
        self._smoothed_width_px: Optional[float] = None
        self._smoothed_corners: Optional[np.ndarray] = None

        # Anti-flicker / temporary detection loss holding state
        self.max_missing_frames = 4
        self._missing_counter = 0
        self._last_valid_outline: Optional[np.ndarray] = None
        self._last_valid_len_px: Optional[float] = None
        self._last_valid_wid_px: Optional[float] = None
        self._last_valid_detection: Optional[Detection] = None

    def reset_smoothing(self):
        """Reset temporal smoothing buffers and held estimate state."""
        self._smoothed_length_px = None
        self._smoothed_width_px = None
        self._smoothed_corners = None
        self._missing_counter = 0
        self._last_valid_outline = None
        self._last_valid_len_px = None
        self._last_valid_wid_px = None
        self._last_valid_detection = None

    def extract_oriented_corners(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> Tuple[np.ndarray, float, float, bool, str]:
        """
        Extract oriented quadrilateral perimeter strictly constrained to the padded YOLO ROI.

        Validates candidate quadrilaterals against physical rectangular geometry.
        Rejects degenerate or out-of-bounds contours and falls back safely to the
        axis-aligned bounding box.

        Returns:
            Tuple of (oriented_corners: np.ndarray (4, 2), length_px: float, width_px: float, is_valid: bool, reason: str)
        """
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]

        # Clamp YOLO box coordinates to frame boundaries
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        bw, bh = x2 - x1, y2 - y1

        # Fallback axis-aligned box with canonical corner ordering
        fallback_corners = order_quad_corners(
            np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        )
        fallback_len = float(max(bw, bh))
        fallback_wid = float(min(bw, bh))

        if bw < 25 or bh < 25:
            return fallback_corners, fallback_len, fallback_wid, False, "BBox too small (<25px)"

        # Task 3: Padded Region of Interest (constrained search space)
        pad_x = int(bw * 0.08)
        pad_y = int(bh * 0.08)
        rx1 = max(0, x1 - pad_x)
        ry1 = max(0, y1 - pad_y)
        rx2 = min(w, x2 + pad_x)
        ry2 = min(h, y2 + pad_y)

        roi = frame[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            return fallback_corners, fallback_len, fallback_wid, False, "ROI empty"

        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi

        # Contrast enhancement to separate chassis from desk without amplifying internal keys
        blurred = cv2.bilateralFilter(gray_roi, d=7, sigmaColor=50, sigmaSpace=50)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)

        # Multi-cue candidate contour generation within ROI:
        # 1. Closed edge detection (chassis perimeter step edges)
        edges = cv2.Canny(enhanced, 30, 110)
        kernel_edge = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_edge)
        cnts_edges, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 2. Otsu thresholding + closing
        _, otsu_bin = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel_otsu = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        closed_otsu = cv2.morphologyEx(otsu_bin, cv2.MORPH_CLOSE, kernel_otsu)
        cnts_otsu, _ = cv2.findContours(closed_otsu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 3. Inverted Otsu (for laptops darker than table)
        closed_inv = cv2.morphologyEx(cv2.bitwise_not(otsu_bin), cv2.MORPH_CLOSE, kernel_otsu)
        cnts_inv, _ = cv2.findContours(closed_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        all_cnts = list(cnts_edges) + list(cnts_otsu) + list(cnts_inv)
        bbox_area = float(bw * bh)

        best_candidate = None
        best_score = -1.0
        best_failure_reason = "No candidate contours in ROI"

        for cnt in all_cnts:
            cnt_area = cv2.contourArea(cnt)
            # Must occupy at least 40% of the YOLO box to be considered a laptop chassis
            if cnt_area < 0.40 * bbox_area:
                continue

            # Candidate Quadrilateral Generators:
            candidate_quads = []

            # Generator A: minAreaRect
            rect = cv2.minAreaRect(cnt)
            candidate_quads.append(cv2.boxPoints(rect))

            # Generator B: Convex hull minAreaRect
            hull = cv2.convexHull(cnt)
            candidate_quads.append(cv2.boxPoints(cv2.minAreaRect(hull)))

            # Generator C: Direct polygon approximation (if 4-sided)
            peri = cv2.arcLength(cnt, True)
            if peri > 0:
                approx = cv2.approxPolyDP(cnt, 0.035 * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    candidate_quads.append(approx.reshape(4, 2).astype(np.float32))

            for quad in candidate_quads:
                # Map from local ROI coordinates to full frame coordinates
                quad_full = quad.copy()
                quad_full[:, 0] += rx1
                quad_full[:, 1] += ry1

                # Task 5: Canonical corner ordering
                quad_ordered = order_quad_corners(quad_full)

                # Task 4: Plausibility validation
                is_valid, score, reason = validate_quadrilateral(quad_ordered, bbox, pad_ratio=0.12)
                if is_valid:
                    if score > best_score:
                        best_score = score
                        # Consistent side dimension calculation
                        side_a = float(
                            (np.linalg.norm(quad_ordered[1] - quad_ordered[0])
                             + np.linalg.norm(quad_ordered[3] - quad_ordered[2])) / 2.0
                        )
                        side_b = float(
                            (np.linalg.norm(quad_ordered[2] - quad_ordered[1])
                             + np.linalg.norm(quad_ordered[0] - quad_ordered[3])) / 2.0
                        )
                        cand_len = max(side_a, side_b)
                        cand_wid = min(side_a, side_b)
                        best_candidate = (quad_ordered, cand_len, cand_wid, reason)
                else:
                    best_failure_reason = reason

        if best_candidate is not None:
            c_corners, c_len, c_wid, c_reason = best_candidate
            return c_corners, c_len, c_wid, True, c_reason

        # Robust rejection: fallback cleanly to axis-aligned box
        return fallback_corners, fallback_len, fallback_wid, False, f"BOUNDARY_UNSTABLE: {best_failure_reason}"

    def check_coplanarity(
        self,
        laptop_corners: np.ndarray,
        marker: ArUcoDetection,
        is_coplanar_confirmed: bool = False,
    ) -> Tuple[bool, List[str]]:
        """
        Evaluate geometric coplanarity indicators between laptop and reference marker.

        Coplanarity risks evaluated:
        1. User physical confirmation (marker placed flat on same table next to laptop base).
        2. Marker quad aspect distortion (severe tilt indicates non-coplanar angle).
        3. Elevation difference (e.g. phone screen held higher than laptop).
        """
        notes: List[str] = []

        # 1. Check user manual confirmation flag
        if is_coplanar_confirmed:
            notes.append("Coplanar: Flat table placement confirmed by user.")
            return True, notes

        # 2. Check marker quadrilateral parallelism / tilt
        sides = marker.side_lengths_px
        top, right, bottom, left = sides[0], sides[1], sides[2], sides[3]
        horiz_ratio = max(top, bottom) / max(min(top, bottom), 1e-6)
        vert_ratio = max(left, right) / max(min(left, right), 1e-6)

        if horiz_ratio > 1.30 or vert_ratio > 1.30:
            notes.append(
                f"Marker tilted significantly relative to camera (ratio: {max(horiz_ratio, vert_ratio):.2f})."
            )
            return False, notes

        # 3. Spatial proximity check: If marker is completely outside of scene context
        m_cx, m_cy = marker.center
        lx_min, ly_min = np.min(laptop_corners, axis=0)
        lx_max, ly_max = np.max(laptop_corners, axis=0)

        # Distance from marker center to laptop bounding box
        dx = max(lx_min - m_cx, 0, m_cx - lx_max)
        dy = max(ly_min - m_cy, 0, m_cy - ly_max)
        dist_to_laptop = math.hypot(dx, dy)

        if dist_to_laptop > 600:
            notes.append("Marker is far from laptop in image space (>600px separation).")

        # By default, without explicit user confirmation of table placement,
        # flag as provisional/unverified coplanarity
        notes.append("Provisional coplanarity: Place marker flat on the same desk surface to confirm.")
        return False, notes

    def estimate(
        self,
        frame: np.ndarray,
        laptop_detection: Optional[Detection],
        marker_detection: Optional[ArUcoDetection],
        is_coplanar_confirmed: bool = False,
    ) -> LaptopMeasurement:
        """
        Run dimension estimation on the detected laptop and reference marker.

        Outputs strictly separated pixel metrics and conditional metric estimates.
        """
        is_stale = False
        stale_frame_count = 0

        # Handle temporary detection loss (anti-flicker / stale holding contract)
        if laptop_detection is None:
            if self._last_valid_outline is not None and self._missing_counter < self.max_missing_frames:
                self._missing_counter += 1
                is_stale = True
                stale_frame_count = self._missing_counter
                corners = self._last_valid_outline.copy()
                length_px = self._last_valid_len_px
                width_px = self._last_valid_wid_px
                laptop_detection = self._last_valid_detection
                is_valid_boundary = True
            else:
                self.reset_smoothing()
                if marker_detection is not None:
                    return LaptopMeasurement(
                        detected=False,
                        marker_detected=True,
                        marker_id=marker_detection.marker_id,
                        marker_avg_side_px=marker_detection.avg_side_px,
                        marker_corners_px=marker_detection.corners,
                        validation_status="NO_LAPTOP_DETECTED",
                        validation_notes=["ArUco marker detected, but no laptop detected in frame."],
                    )
                return LaptopMeasurement(validation_status="NO_OBJECTS_DETECTED")
        else:
            self._missing_counter = 0
            # 1. Extract raw pixel boundaries from padded YOLO ROI
            raw_corners, raw_len_px, raw_wid_px, is_valid_boundary, diag_reason = (
                self.extract_oriented_corners(frame, laptop_detection.bbox)
            )

            # Task 6: Apply temporal smoothing ONLY after a valid quadrilateral is found
            if is_valid_boundary:
                if self._smoothed_corners is None:
                    self._smoothed_corners = raw_corners.copy()
                    self._smoothed_length_px = raw_len_px
                    self._smoothed_width_px = raw_wid_px
                else:
                    a = self.smoothing_alpha
                    smooth_c = (1.0 - a) * self._smoothed_corners + a * raw_corners
                    self._smoothed_corners = order_quad_corners(smooth_c)
                    self._smoothed_length_px = (1.0 - a) * self._smoothed_length_px + a * raw_len_px
                    self._smoothed_width_px = (1.0 - a) * self._smoothed_width_px + a * raw_wid_px

                # Update last valid outline cache
                self._last_valid_outline = self._smoothed_corners.copy()
                self._last_valid_len_px = self._smoothed_length_px
                self._last_valid_wid_px = self._smoothed_width_px
                self._last_valid_detection = laptop_detection

                corners = self._smoothed_corners.copy()
                length_px = self._smoothed_length_px
                width_px = self._smoothed_width_px
            else:
                # Boundary is unstable: do NOT contaminate smoothing buffer!
                # Use clean fallback bounding box
                corners = raw_corners.copy()
                length_px = raw_len_px
                width_px = raw_wid_px

        aspect = length_px / max(width_px, 1e-6)

        # Base measurement object
        m = LaptopMeasurement(
            detected=True,
            confidence=laptop_detection.confidence if laptop_detection else 0.0,
            bbox_xyxy=laptop_detection.bbox if laptop_detection else (0, 0, 0, 0),
            oriented_corners_px=corners,
            is_valid_boundary=is_valid_boundary,
            is_stale=is_stale,
            stale_frame_count=stale_frame_count,
            length_px=length_px,
            width_px=width_px,
            aspect_ratio=aspect,
            physical_marker_cm=self.physical_marker_cm,
        )

        # Attach reference marker observation if detected in frame
        if marker_detection is not None:
            m.marker_detected = True
            m.marker_id = marker_detection.marker_id
            m.marker_avg_side_px = marker_detection.avg_side_px
            m.marker_corners_px = marker_detection.corners
        else:
            m.marker_detected = False

        # Task 6 & 7: Check held stale status
        if is_stale:
            m.validation_status = "HOLDING_STALE_ESTIMATE"
            m.confidence_score = 0.40 * m.confidence
            m.validation_notes.append(
                f"HOLDING_STALE_ESTIMATE: Laptop detection temporarily lost (held frame {stale_frame_count}/{self.max_missing_frames})."
            )
            # Never present stale values as fresh metric measurements!
            return m

        # Task 7: Check boundary instability
        if not is_valid_boundary:
            m.validation_status = "BOUNDARY_UNSTABLE"
            m.confidence_score = 0.35 * m.confidence
            m.validation_notes.append(diag_reason)
            # Safely suppress metric calculations on unstable boundary
            return m

        # 3. Handle marker-less state
        if marker_detection is None:
            m.validation_status = "NO_MARKER_DETECTED"
            m.confidence_score = 0.50 * laptop_detection.confidence
            m.validation_notes.append("Raw pixel dimensions only. Place ArUco marker for scale.")
            return m

        # 4. Check coplanarity (marker is present and boundary is valid)
        is_coplanar, coplanar_notes = self.check_coplanarity(
            corners, marker_detection, is_coplanar_confirmed
        )
        m.is_coplanar = is_coplanar
        m.validation_notes.extend(coplanar_notes)

        # 6. Physical Scale Validation
        if self.physical_marker_cm is None or self.physical_marker_cm <= 0:
            m.validation_status = "PIXEL_ONLY_UNVERIFIED"
            m.confidence_score = 0.60 * laptop_detection.confidence
            m.validation_notes.append(
                "Physical marker size uncalibrated. All measurements remain in pixels."
            )
            return m

        # Scale in pixels per cm
        scale_px_per_cm = marker_detection.avg_side_px / self.physical_marker_cm
        m.scale_px_per_cm = scale_px_per_cm

        if not is_coplanar and self.require_coplanar:
            m.validation_status = "NON_COPLANAR_WARNING"
            m.confidence_score = 0.40 * laptop_detection.confidence
            m.validation_notes.append(
                "Metric scale suppressed: Marker is not verified coplanar with laptop base."
            )
            # Metric dimensions remain None for safety!
            return m

        # 7. Compute Metric Dimensions via Planar Homography Projection
        try:
            # Marker coordinates in its physical metric space (cm)
            S = self.physical_marker_cm
            marker_metric_pts = np.array(
                [[0.0, 0.0], [S, 0.0], [S, S], [0.0, S]], dtype=np.float32
            )

            # Homography from image pixels to desk plane coordinates
            H, _ = cv2.findHomography(marker_detection.corners, marker_metric_pts)
            if H is not None:
                # Transform laptop corners to metric plane
                corners_homog = cv2.perspectiveTransform(
                    corners.reshape(-1, 1, 2), H
                ).reshape(-1, 2)

                d01 = float(np.linalg.norm(corners_homog[1] - corners_homog[0]))
                d12 = float(np.linalg.norm(corners_homog[2] - corners_homog[1]))
                m.estimated_length_cm = max(d01, d12)
                m.estimated_width_cm = min(d01, d12)
            else:
                # Direct scaling fallback
                m.estimated_length_cm = length_px / scale_px_per_cm
                m.estimated_width_cm = width_px / scale_px_per_cm

            m.validation_status = "COPLANAR_ESTIMATED"
            m.confidence_score = 0.85 * laptop_detection.confidence
            m.validation_notes.append(
                f"Metric estimated using {S:.1f}cm reference marker on verified plane."
            )
        except Exception as e:
            logger.warning(f"Error computing homography metric dimensions: {e}")
            m.estimated_length_cm = length_px / scale_px_per_cm
            m.estimated_width_cm = width_px / scale_px_per_cm
            m.validation_status = "DIRECT_SCALE_FALLBACK"
            m.confidence_score = 0.70 * laptop_detection.confidence

        return m

    def annotate(
        self,
        frame: np.ndarray,
        measurement: LaptopMeasurement,
        fps: Optional[float] = None,
    ) -> np.ndarray:
        """
        Draw oriented bounding polygon, corner coordinates, dimension callouts,
        and Phase 2.2 diagnostic HUD on the frame.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        # 1. Draw laptop oriented bounding box if detected
        if measurement.detected:
            pts = measurement.oriented_corners_px.astype(int)

            # Polygon outline color
            if measurement.is_stale:
                poly_color = (0, 160, 240)  # Orange-Yellow for held stale
                pt_color = (0, 160, 240)
            elif not measurement.is_valid_boundary:
                poly_color = (0, 190, 255)  # Amber for unstable boundary fallback
                pt_color = (0, 190, 255)
            elif measurement.is_coplanar:
                poly_color = (0, 255, 120)  # Bright Green
                pt_color = (0, 255, 120)
            else:
                poly_color = (0, 230, 255)  # Bright Cyan for stable pixel outline
                pt_color = (0, 255, 120)

            cv2.polylines(annotated, [pts], isClosed=True, color=poly_color, thickness=2, lineType=cv2.LINE_AA)

            # Draw corner anchor points
            for pt in pts:
                cv2.circle(annotated, (pt[0], pt[1]), 4, pt_color, -1, cv2.LINE_AA)

            # Draw dimension labels directly on the box edges
            mid_top = ((pts[0, 0] + pts[1, 0]) // 2, (pts[0, 1] + pts[1, 1]) // 2)
            tag_prefix = ""
            if measurement.is_stale:
                tag_prefix = "[STALE] "
            elif not measurement.is_valid_boundary:
                tag_prefix = "[UNSTABLE] "

            dim_label = f"{tag_prefix}L: {measurement.length_px:.1f}px"
            if measurement.estimated_length_cm is not None:
                dim_label += f" ({measurement.estimated_length_cm:.1f}cm)"

            cv2.putText(
                annotated,
                dim_label,
                (mid_top[0] - 30, max(20, mid_top[1] - 8)),
                font,
                0.46,
                poly_color,
                1,
                cv2.LINE_AA,
            )

        # ------------------ TOP-LEFT PHASE 2.2 HUD ------------------
        hud_w, hud_h = 560, 150
        hud_overlay = annotated.copy()
        cv2.rectangle(hud_overlay, (10, 10), (10 + hud_w, 10 + hud_h), (14, 18, 22), -1)
        cv2.addWeighted(hud_overlay, 0.88, annotated, 0.12, 0, annotated)

        # Border color based on validation status
        if measurement.validation_status == "COPLANAR_ESTIMATED":
            border_col = (0, 255, 120)  # Bright Green
        elif measurement.validation_status == "NON_COPLANAR_WARNING":
            border_col = (0, 140, 255)  # Orange / Warning
        elif measurement.validation_status == "HOLDING_STALE_ESTIMATE":
            border_col = (0, 160, 240)  # Orange-Yellow / Held Stale
        elif measurement.validation_status == "BOUNDARY_UNSTABLE":
            border_col = (0, 190, 255)  # Amber / Warning Unstable
        elif measurement.detected:
            border_col = (0, 210, 255)  # Cyan
        else:
            border_col = (120, 130, 140)  # Gray

        cv2.rectangle(annotated, (10, 10), (10 + hud_w, 10 + hud_h), border_col, 2)

        # Row 1: Title & FPS
        cv2.putText(
            annotated,
            "VIRTUAL LOGISTICS [PHASE 2.2 - DIMENSION ESTIMATOR]",
            (20, 32),
            font,
            0.50,
            (0, 230, 255),
            2,
            cv2.LINE_AA,
        )
        if fps is not None:
            cv2.putText(annotated, f"| {fps:.1f} FPS", (460, 32), font, 0.44, (190, 200, 210), 1, cv2.LINE_AA)

        # Row 2: Validation Status Badge
        status_text = f"STATUS: [ {measurement.validation_status} ]"
        cv2.putText(annotated, status_text, (20, 56), font, 0.48, border_col, 2, cv2.LINE_AA)

        # Row 3: Raw Pixel Measurements
        if measurement.detected:
            prefix = "PIXEL SIZE:        "
            if measurement.is_stale:
                prefix = "PIXEL SIZE [STALE]:"
            elif not measurement.is_valid_boundary:
                prefix = "PIXEL SIZE [BBOX]: "

            pix_str = (
                f"{prefix} {measurement.length_px:.1f}px (L) x "
                f"{measurement.width_px:.1f}px (W) | Aspect: {measurement.aspect_ratio:.2f}"
            )
            cv2.putText(annotated, pix_str, (20, 80), font, 0.44, border_col, 1, cv2.LINE_AA)
        else:
            cv2.putText(
                annotated,
                "PIXEL SIZE:  Waiting for laptop detection in camera view...",
                (20, 80),
                font,
                0.42,
                (170, 180, 190),
                1,
                cv2.LINE_AA,
            )

        # Row 4: Physical Metric Dimensions
        if measurement.estimated_length_cm is not None and measurement.estimated_width_cm is not None:
            metric_str = (
                f"METRIC (EST): {measurement.estimated_length_cm:.2f} cm (L) x "
                f"{measurement.estimated_width_cm:.2f} cm (W)  [Scale: {measurement.scale_px_per_cm:.2f} px/cm]"
            )
            cv2.putText(annotated, metric_str, (20, 104), font, 0.44, (0, 255, 120), 1, cv2.LINE_AA)
        else:
            disc_metric = (
                "METRIC SCALE: [ UNCALIBRATED ] Requires verified physical marker on table plane."
            )
            cv2.putText(annotated, disc_metric, (20, 104), font, 0.40, (140, 160, 175), 1, cv2.LINE_AA)

        # Row 5: Coplanarity & Safety Notes
        note_str = measurement.validation_notes[0] if measurement.validation_notes else "Ready."
        cv2.putText(annotated, f"Note: {note_str[:68]}", (20, 126), font, 0.36, (180, 190, 200), 1, cv2.LINE_AA)

        # Row 6: Non-fudge disclaimer
        disc_text = "Zero-Fudge Policy: Manufacturer specs are NOT used to tune or scale outputs."
        cv2.putText(annotated, disc_text, (20, 146), font, 0.33, (110, 125, 135), 1, cv2.LINE_AA)

        # Bottom controls bar
        bar_h = 30
        bar_overlay = annotated.copy()
        cv2.rectangle(bar_overlay, (0, h - bar_h), (w, h), (14, 17, 22), -1)
        cv2.addWeighted(bar_overlay, 0.85, annotated, 0.15, 0, annotated)
        ctrl_text = "Controls: [Q] Quit | [S] Snapshot | [Space] Toggle Coplanar Confirmation"
        cv2.putText(annotated, ctrl_text, (15, h - 9), font, 0.46, (230, 235, 240), 1, cv2.LINE_AA)

        return annotated
