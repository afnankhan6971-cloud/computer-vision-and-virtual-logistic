# Computer Vision & Virtual Logistics

This repository combines two computer-vision workflows powered by Ultralytics YOLO and OpenCV:

1. **VisionLive AI (YOLOv11 + Flask Dashboard)** — `app.py`, `main.py`, `first_detection.py`, `train.py`, `vision_utils.py`, `templates/index.html`
2. **VisionLogix (Virtual Logistics & ArUco Calibration / Dimension Estimation)** — `run_web.py`, `live_detect.py`, `src/`, `web/`, `markers/`

---

## Part 1: VisionLive AI — Real-Time YOLOv11 Object Detection & Training

### Quick Start
```bash
pip install -r requirements.txt
```

- **Run Web Dashboard (`http://localhost:5000`):**
  ```bash
  python app.py
  ```
- **Run Desktop OpenCV Window (with automatic webcam/demo fallback):**
  ```bash
  python main.py
  ```
- **Train / Fine-Tune YOLOv11 on `coco128.yaml` (`runs/detect/train/weights/best.pt`):**
  ```bash
  python train.py
  ```

---

## Part 2: Virtual Logistics — Phase 1: Live Parcel & Object Detection

A real-time object detection prototype optimized for macOS on Apple Silicon (M-series / M2), built with Python, OpenCV, and Ultralytics YOLO.

### Phase 1 Overview

Phase 1 establishes the vision and perception foundation for the Virtual Logistics system:
- **Live Video Streaming:** Captures real-time frames from MacBook's built-in FaceTime HD camera or connected webcams via macOS AVFoundation.
- **YOLO Object Detection:** Runs pretrained Ultralytics models (`yolov8n.pt` by default) with real-time bounding boxes, class labels, and confidence percentages.
- **Hardware Acceleration:** Supports both standard **CPU** inference (configured as default for rock-solid stability) and Apple Silicon **MPS** (Metal Performance Shaders) with on-the-fly toggling.
- **Diagnostics & Error Handling:** Explicit handling for macOS camera permission prompts, camera contention, missing model weights, and read errors.

### Project Structure

```text
virtual-logistics/
├── .gitignore               # Ignores venv, caches, extra weights, and snapshots
├── requirements.txt         # Core dependencies
├── app.py                   # VisionLive AI Flask web server (port 5000)
├── main.py                  # Desktop YOLOv11 webcam / demo runner
├── first_detection.py       # Standalone detection entrypoint
├── train.py                 # YOLOv11 training script (coco128.yaml)
├── vision_utils.py          # Shared camera, model, and demo helpers
├── templates/index.html     # VisionLive AI frontend UI
├── src/
│   ├── __init__.py          # Package initialization
│   ├── config.py            # App configuration and logistics-relevant class mapping
│   ├── camera.py            # CameraManager with AVFoundation support & macOS diagnostics
│   └── detector.py          # YOLODetector with CPU/MPS toggling and HUD overlays
├── test_setup.py            # Automated system & smoke verification script
├── webcam_test.py           # Standalone camera feed test with clean 'q' exit
├── live_detect.py           # Main Phase 1 live detection application
├── run_web.py               # VisionLogix FastAPI dashboard (port 8000)
└── README.md                # Documentation and troubleshooting guide
```

### Verification & Usage (VisionLogix)

#### Step 1: Run System & Smoke Verification
```bash
python test_setup.py
```

#### Step 2: Test Camera Feed
```bash
python webcam_test.py
```

#### Step 3: Launch Live Object Detection
```bash
python live_detect.py
```

| Flag | Default | Description |
|---|---|---|
| `--camera` | `0` | Camera device index (`0` for built-in FaceTime HD camera) |
| `--model` | `yolov8n.pt` | Model weights (`yolov8n.pt`, `yolov8s.pt`, `yolo11n.pt`) |
| `--device` | `cpu` | Device: `cpu` or `mps` (Metal) |
| `--conf` | `0.40` | Initial confidence detection threshold |
| `--width` | `1280` | Target frame capture width |
| `--height` | `720` | Target frame capture height |
| `--headless`| `False` | Run single-frame capture & test without opening a GUI window |

### Phase 2.1: Reference Marker & Camera Calibration
```bash
python generate_marker.py --checkerboard
python test_aruco.py
python calibration_test.py
```

### Phase 2.2: Laptop Dimension Estimation & Robust Boundary Extraction
```bash
python test_measurement.py
python laptop_measure_test.py
python laptop_measure_test.py --marker-size-cm 5.0 --coplanar
```

### VisionLogix — Web Application & Virtual Warehouse Dashboard (`http://localhost:8000`)
```bash
python3 run_web.py --port 8000
```

### Running All Automated Tests
```bash
python3 -m pytest -v
```
