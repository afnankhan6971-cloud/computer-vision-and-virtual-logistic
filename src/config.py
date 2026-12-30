"""Configuration settings for Phase 1 Live Detection."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class AppConfig:
    # Camera settings
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    fps_target: int = 30
    camera_warmup_timeout_sec: float = 5.0
    camera_init_retries: int = 2
    camera_retry_delay_sec: float = 0.5
    camera_max_recovery_attempts: int = 2

    # Model settings
    # Defaulting to yolov8n.pt (Nano model: fast, light, ~6MB download)
    model_name: str = "yolov8n.pt"
    confidence_threshold: float = 0.40
    iou_threshold: float = 0.45

    # Device configuration
    # Apple Silicon M2 supports both CPU and MPS (Metal Performance Shaders).
    # Defaulting to 'cpu' initially for maximum stability per project instructions.
    device: str = "cpu"

    # Display / GUI settings
    window_title: str = "Virtual Logistics — Phase 1 Live Object Detection"
    font_scale: float = 0.55
    font_thickness: int = 2

    # Directory for snapshots
    snapshot_dir: Path = Path("snapshots")

    # Phase 2.1: ArUco Reference Marker & Calibration settings
    aruco_dict_name: str = "DICT_6X6_250"
    default_marker_id: int = 23
    markers_dir: Path = Path("markers")
    calibration_frames_dir: Path = Path("calibration_frames")


# Provisional metadata from Apple technical specifications (13-inch MacBook Air M2)
# IMPORTANT: This metadata is for provisional comparison only and MUST NOT be used
# as ground truth or used to silently scale/force camera measurements.
MACBOOK_AIR_M2_PROVISIONAL_SPECS = {
    "model": "MacBook Air 13-inch (M2, 2022)",
    "published_width_cm": 30.41,
    "published_depth_cm": 21.50,
    "published_height_cm": 1.13,
    "display_diagonal_inches": 13.6,
    "weight_kg": 1.24,
    "disclaimer": (
        "Provisional reference metadata from Apple published specifications. "
        "Must NOT be treated as verified ground truth without physical measurement."
    ),
}


# Common COCO classes that appear in logistics/office/warehouse testing
LOGISTICS_RELEVANT_CLASSES = {
    "backpack",
    "umbrella",
    "handbag",
    "suitcase",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
}
