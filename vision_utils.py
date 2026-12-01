"""Shared helpers for model discovery, camera probing, demo frames, and HUD drawing."""

import math
import os
from glob import glob

# Must be configured before importing cv2 so OpenCV applies them during init.
os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_MSMF", "0")

import cv2
import numpy as np
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def resolve_path(relative_path):
    """Resolve a path relative to the project root."""
    return os.path.join(BASE_DIR, relative_path)


def find_trained_weights():
    """Return the most recently modified trained best.pt inside runs/detect/train*."""
    pattern = os.path.join(BASE_DIR, "runs", "detect", "train*", "weights", "best.pt")
    candidates = [p for p in glob(pattern) if os.path.isfile(p)]
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def get_available_models():
    """Build the registry of selectable YOLO models."""
    models = {}
    pretrained = resolve_path("yolo11n.pt")
    models["yolo11n"] = {
        "path": pretrained if os.path.exists(pretrained) else "yolo11n.pt",
        "name": "YOLOv11n (Pretrained)",
    }

    trained = find_trained_weights()
    if trained:
        models["coco_trained"] = {
            "path": trained,
            "name": "COCO Trained (best.pt)",
        }
    return models


def load_preferred_model():
    """Load trained weights if present, otherwise fall back to pretrained YOLOv11n."""
    trained = find_trained_weights()
    pretrained = resolve_path("yolo11n.pt")
    model_path = trained or (pretrained if os.path.exists(pretrained) else "yolo11n.pt")

    print(f"Loading YOLO model from: {model_path}...", flush=True)
    model = YOLO(model_path)
    print("Model loaded successfully.", flush=True)
    return model, model_path


def open_camera(max_index=4):
    """Scan available webcam indices and backends on Windows and verify frame capture."""
    for idx in range(max_index):
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            cap = None
            try:
                cap = cv2.VideoCapture(idx, backend)
                if not cap.isOpened():
                    cap.release()
                    continue

                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

                # Allow a few warmup reads because some webcams return empty first frames.
                for _ in range(3):
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        return cap, idx
                cap.release()
            except Exception:
                if cap is not None:
                    cap.release()
    return None, None


def get_asset_image():
    """Load Ultralytics sample image for demo mode if available."""
    try:
        from ultralytics.utils import ASSETS

        bus_path = str(ASSETS / "bus.jpg")
        if os.path.exists(bus_path):
            return cv2.imread(bus_path)
    except Exception:
        pass
    return None


def create_demo_frame(asset_img, frame_count):
    """Generate an animated simulated camera feed when no physical webcam is present."""
    h, w = 720, 1280
    if asset_img is not None:
        ah, aw = asset_img.shape[:2]
        crop_w = max(1, int(aw * 0.85))
        crop_h = max(1, int(ah * 0.85))
        max_dx = max(0, aw - crop_w)
        max_dy = max(0, ah - crop_h)
        dx = int((math.sin(frame_count * 0.03) + 1) * 0.5 * max_dx)
        dy = int((math.cos(frame_count * 0.02) + 1) * 0.5 * max_dy)
        cropped = asset_img[dy : dy + crop_h, dx : dx + crop_w]
        frame = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        frame = np.full((h, w, 3), (24, 20, 20), dtype=np.uint8)

    cv2.rectangle(frame, (15, 15), (w - 15, 60), (12, 16, 26), -1)
    cv2.rectangle(frame, (15, 15), (w - 15, 60), (0, 215, 255), 1)
    cv2.putText(
        frame,
        "SIMULATION DEMO FEED (No physical webcam detected - Press 'q' to quit)",
        (28, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 235, 255),
        2,
        cv2.LINE_AA,
    )
    return frame


def run_opencv_window(custom_source=None):
    """Run live YOLO object detection in an OpenCV window."""
    model, _ = load_preferred_model()
    cap = None
    static_image = None
    is_demo = False
    is_webcam = False

    if custom_source is not None:
        if custom_source.isdigit():
            cam_idx = int(custom_source)
            cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(cam_idx)
            if cap.isOpened():
                is_webcam = True
                print(f"Connected to Webcam at index {cam_idx}.", flush=True)
            else:
                cap.release()
                cap = None
                print(f"Warning: Could not open camera index {cam_idx}. Scanning...", flush=True)
        elif os.path.exists(custom_source):
            ext = os.path.splitext(custom_source)[1].lower()
            if ext in IMAGE_EXTENSIONS:
                static_image = cv2.imread(custom_source)
                if static_image is None:
                    print(f"Warning: Could not decode image '{custom_source}'. Scanning...", flush=True)
                else:
                    print(f"Loaded image source: {custom_source}", flush=True)
            else:
                print(f"Opening video source: {custom_source}...", flush=True)
                cap = cv2.VideoCapture(custom_source)
                if not cap.isOpened():
                    cap.release()
                    cap = None
                    print(f"Warning: Could not open video '{custom_source}'. Scanning...", flush=True)
        else:
            print(f"Warning: Source '{custom_source}' not found. Scanning for webcams...", flush=True)

    if static_image is None and (cap is None or not cap.isOpened()):
        print("Probing available webcam devices...", flush=True)
        cap, cam_idx = open_camera()
        if cap is not None:
            is_webcam = True
            print(f"Connected to Webcam at index {cam_idx}.", flush=True)
        else:
            is_demo = True
            print("=" * 68, flush=True)
            print("[INFO] No physical webcam detected on indices 0-3.", flush=True)
            print("[INFO] Launching in Interactive Demo Mode (Simulated Camera Feed).", flush=True)
            print("=" * 68, flush=True)

    print("Running YOLO detection. Press 'q' or 'Esc' on the video window to quit.", flush=True)
    asset_img = get_asset_image() if is_demo else None
    frame_count = 0
    read_failures = 0

    try:
        while True:
            if static_image is not None:
                img = static_image.copy()
            elif is_demo:
                img = create_demo_frame(asset_img, frame_count)
            else:
                success, img = cap.read()
                if not success or img is None:
                    read_failures += 1
                    if not is_webcam and custom_source:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        if read_failures > 5:
                            break
                        cv2.waitKey(10)
                        continue
                    if read_failures > 30:
                        print("Camera stream lost. Switching to Demo Mode.", flush=True)
                        cap.release()
                        cap = None
                        is_demo = True
                        is_webcam = False
                        asset_img = get_asset_image()
                        continue
                    cv2.waitKey(15)
                    continue
                read_failures = 0
                if is_webcam:
                    img = cv2.flip(img, 1)

            frame_count += 1
            results = model(img, verbose=False)
            result = results[0]

            for box, confidence, class_id in zip(
                result.boxes.xyxy, result.boxes.conf, result.boxes.cls
            ):
                x1, y1, x2, y2 = map(int, box[:4])
                c_id = int(class_id)
                c_name = result.names[c_id]
                conf_val = float(confidence)
                label = f"{c_name} {conf_val:.2f}"

                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label_y = max(y1 - 10, 20)
                cv2.putText(
                    img,
                    label,
                    (x1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

            cv2.imshow("YOLO Detection", img)
            delay = 30 if (is_demo or static_image is not None) else 1
            key = cv2.waitKey(delay) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            try:
                if cv2.getWindowProperty("YOLO Detection", cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
