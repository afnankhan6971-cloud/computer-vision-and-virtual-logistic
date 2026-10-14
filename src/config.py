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
