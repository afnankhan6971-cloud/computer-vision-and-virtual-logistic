"""YOLO Object Detector wrapper for Ultralytics models on macOS (CPU & MPS)."""

import logging
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.config import LOGISTICS_RELEVANT_CLASSES

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Represents a single detected object."""
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    class_id: int
    class_name: str
    is_logistics_relevant: bool


class DetectorError(Exception):
    """Custom exception raised when model loading or inference fails."""
    pass


class YOLODetector:
    """Wrapper around Ultralytics YOLO with Apple Silicon hardware acceleration support."""

    def __init__(self, model_name: str = "yolov8n.pt", device: str = "cpu"):
        self.model_name = model_name
        self.device = self._validate_device(device)
        self.model: Optional[YOLO] = None
        self._load_model()

        # Color palette for distinct classes
        np.random.seed(42)
        self.colors = np.random.randint(50, 255, size=(100, 3)).tolist()

    def _validate_device(self, requested_device: str) -> str:
        """Validate whether requested device (cpu/mps) is available on this system."""
        dev = requested_device.lower().strip()
        if dev == "mps":
            if torch.backends.mps.is_available():
                logger.info("Apple Silicon Metal Performance Shaders (MPS) is available.")
                return "mps"
            else:
                logger.warning("MPS requested but not available. Falling back to CPU.")
                return "cpu"
        return "cpu"

    def set_device(self, new_device: str) -> Tuple[bool, str, str]:
        """Switch device between CPU and MPS dynamically with safety verification.

        Returns:
            Tuple of (success: bool, current_device: str, status_message: str)
        """
        requested = new_device.lower().strip()
        if requested == "mps":
            if not torch.backends.mps.is_available():
                msg = "MPS is not available on this macOS system."
                logger.warning(msg)
                return False, self.device, msg

            # Safety test: verify model can run a forward pass on MPS without errors
            try:
                if self.model is not None:
                    dummy_test = np.zeros((64, 64, 3), dtype=np.uint8)
                    self.model(dummy_test, device="mps", verbose=False)
                self.device = "mps"
                msg = "Switched to MPS (Apple Silicon GPU)"
                logger.info(f"Detector active device: {msg}")
                return True, "mps", msg
            except Exception as e:
                msg = f"MPS switch failed ({e}). Reverted to CPU."
                logger.error(msg)
                self.device = "cpu"
                return False, "cpu", msg
        else:
            self.device = "cpu"
            msg = "Switched to CPU"
            logger.info(f"Detector active device: {msg}")
            return True, "cpu", msg

    def toggle_device(self) -> Tuple[bool, str, str]:
        """Toggle between CPU and MPS with validation."""
        next_dev = "mps" if self.device == "cpu" else "cpu"
        return self.set_device(next_dev)

    def _load_model(self):
        """Load pretrained YOLO weights, downloading automatically if necessary."""
        logger.info(f"Loading YOLO model '{self.model_name}' on device '{self.device}'...")
        try:
            self.model = YOLO(self.model_name)
            # Run a dummy warmup forward pass
            dummy_frame = np.zeros((320, 320, 3), dtype=np.uint8)
            self.model(dummy_frame, device=self.device, verbose=False)
            logger.info(f"Model '{self.model_name}' successfully loaded and initialized on {self.device.upper()}.")
        except Exception as e:
            msg = (
                f"\n"
                f"====================================================================\n"
                f" [MODEL INITIALIZATION FAILED]\n"
                f" Failed to load or download model '{self.model_name}'.\n"
                f" Error: {e}\n"
                f"--------------------------------------------------------------------\n"
                f" Troubleshooting:\n"
                f" 1. Internet Connection: Pretrained weights are downloaded on first run.\n"
                f"    Ensure you are connected to the internet.\n"
                f" 2. Local Weights: You can manually place '{self.model_name}' into\n"
                f"    this project directory.\n"
                f" 3. Device Compatibility: If running on 'mps', try running with CPU:\n"
                f"    python live_detect.py --device cpu\n"
                f"====================================================================\n"
            )
            logger.error(msg)
            raise DetectorError(msg) from e

    def detect(
        self,
        frame: np.ndarray,
        confidence_threshold: float = 0.40,
        iou_threshold: float = 0.45,
    ) -> Tuple[List[Detection], float]:
        """
        Run object detection on an input frame.

        Returns:
            Tuple of (list of Detections, inference latency in ms)
        """
        if self.model is None:
            raise DetectorError("YOLO model is not initialized.")

        t_start = time.perf_counter()
        results = self.model(
            frame,
            conf=confidence_threshold,
            iou=iou_threshold,
            device=self.device,
            verbose=False,
        )
        latency_ms = (time.perf_counter() - t_start) * 1000.0

        detections: List[Detection] = []
        if not results:
            return detections, latency_ms

        result = results[0]
        boxes = result.boxes

        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            names = self.model.names

            for box, conf, cls_id in zip(xyxy, confs, cls_ids):
                x1, y1, x2, y2 = map(int, box)
                class_name = names.get(cls_id, f"class_{cls_id}")
                is_logistics = class_name.lower() in LOGISTICS_RELEVANT_CLASSES

                detections.append(
                    Detection(
                        bbox=(x1, y1, x2, y2),
                        confidence=float(conf),
                        class_id=cls_id,
                        class_name=class_name,
                        is_logistics_relevant=is_logistics,
                    )
                )

        return detections, latency_ms

    def annotate(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        fps: Optional[float] = None,
        latency_ms: Optional[float] = None,
        conf_threshold: Optional[float] = None,
        status_toast: Optional[str] = None,
        toast_color: Tuple[int, int, int] = (0, 255, 200),
    ) -> np.ndarray:
        """
        Render crisp bounding boxes, labels, HUD overlays, and toast notifications onto the frame.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        # Draw each detection
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = self.colors[det.class_id % len(self.colors)]

            # Highlight logistics-relevant objects (e.g. brighter outline or special tag)
            thickness = 2
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            # Label text
            label = f"{det.class_name} {det.confidence * 100:.1f}%"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            text_thickness = 1

            (tw, th), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)
            label_y1 = max(0, y1 - th - baseline - 4)
            label_y2 = y1

            # Filled label banner
            cv2.rectangle(
                annotated,
                (x1, label_y1),
                (x1 + tw + 8, label_y2),
                color,
                -1,
            )

            # Text (black for light colors, white for dark)
            brightness = (color[0] * 0.114 + color[1] * 0.587 + color[2] * 0.299)
            text_color = (0, 0, 0) if brightness > 128 else (255, 255, 255)

            cv2.putText(
                annotated,
                label,
                (x1 + 4, y1 - 4),
                font,
                font_scale,
                text_color,
                text_thickness,
                cv2.LINE_AA,
            )

        # Draw sleek HUD in the top-left corner
        hud_w, hud_h = 360, 95
        hud_overlay = annotated.copy()
        cv2.rectangle(hud_overlay, (10, 10), (10 + hud_w, 10 + hud_h), (20, 24, 28), -1)
        cv2.addWeighted(hud_overlay, 0.75, annotated, 0.25, 0, annotated)
        cv2.rectangle(annotated, (10, 10), (10 + hud_w, 10 + hud_h), (70, 80, 90), 1)

        font = cv2.FONT_HERSHEY_SIMPLEX
        title_text = "VIRTUAL LOGISTICS [PHASE 1]"
        cv2.putText(annotated, title_text, (20, 32), font, 0.55, (0, 230, 255), 1, cv2.LINE_AA)

        fps_str = f"{fps:.1f} FPS" if fps is not None else "-- FPS"
        lat_str = f"{latency_ms:.1f}ms" if latency_ms is not None else "--ms"
        perf_text = f"Device: {self.device.upper()} | Infer: {lat_str} | {fps_str}"
        cv2.putText(annotated, perf_text, (20, 56), font, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

        conf_str = f"Conf: {conf_threshold:.2f}" if conf_threshold is not None else ""
        count_str = f"Objects: {len(detections)}"
        stats_text = f"{count_str} | {conf_str} | Model: {self.model_name}"
        cv2.putText(annotated, stats_text, (20, 78), font, 0.42, (180, 200, 220), 1, cv2.LINE_AA)

        # Draw toast banner notification if active
        if status_toast:
            font_scale_t = 0.50
            (tw_t, th_t), _ = cv2.getTextSize(status_toast, font, font_scale_t, 1)
            t_pad_x, t_pad_y = 10, 7
            tx1, ty1 = 10, 115
            tx2, ty2 = tx1 + tw_t + t_pad_x * 2, ty1 + th_t + t_pad_y * 2
            # Draw semi-transparent card
            toast_overlay = annotated.copy()
            cv2.rectangle(toast_overlay, (tx1, ty1), (tx2, ty2), (18, 22, 26), -1)
            cv2.addWeighted(toast_overlay, 0.85, annotated, 0.15, 0, annotated)
            cv2.rectangle(annotated, (tx1, ty1), (tx2, ty2), toast_color, 2)
            cv2.putText(
                annotated,
                status_toast,
                (tx1 + t_pad_x, ty1 + th_t + t_pad_y - 2),
                font,
                font_scale_t,
                toast_color,
                1,
                cv2.LINE_AA,
            )

        # Draw controls bar at the bottom
        bar_h = 28
        bar_overlay = annotated.copy()
        cv2.rectangle(bar_overlay, (0, h - bar_h), (w, h), (15, 18, 22), -1)
        cv2.addWeighted(bar_overlay, 0.8, annotated, 0.2, 0, annotated)
        controls_text = "Controls: [Q] Quit | [M] Toggle CPU/MPS | [+/-] Conf Threshold | [S] Snapshot"
        cv2.putText(annotated, controls_text, (15, h - 9), font, 0.42, (170, 180, 190), 1, cv2.LINE_AA)

        return annotated
