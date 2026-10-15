# Virtual Logistics — Phase 1: Live Parcel & Object Detection

A real-time object detection prototype optimized for macOS on Apple Silicon (M-series / M2), built with Python, OpenCV, and Ultralytics YOLO.

---

## 📋 Phase 1 Overview

Phase 1 establishes the vision and perception foundation for the Virtual Logistics system:
- **Live Video Streaming:** Captures real-time frames from MacBook's built-in FaceTime HD camera or connected webcams via macOS AVFoundation.
- **YOLO Object Detection:** Runs pretrained Ultralytics models (`yolov8n.pt` by default) with real-time bounding boxes, class labels, and confidence percentages.
- **Hardware Acceleration:** Supports both standard **CPU** inference (configured as default for rock-solid stability) and Apple Silicon **MPS** (Metal Performance Shaders) with on-the-fly toggling.
- **Diagnostics & Error Handling:** Explicit handling for macOS camera permission prompts, camera contention, missing model weights, and read errors.

---

## 🗂 Project Structure

```
virtual-logistics/
├── .gitignore               # Ignores venv, caches, weights, and snapshots
├── requirements.txt         # Core dependencies (ultralytics, opencv, torch, numpy)
├── src/
│   ├── __init__.py          # Package initialization
│   ├── config.py            # App configuration and logistics-relevant class mapping
│   ├── camera.py            # CameraManager with AVFoundation support & macOS diagnostics
│   └── detector.py          # YOLODetector with CPU/MPS toggling and HUD overlays
├── test_setup.py            # Automated system & smoke verification script
├── webcam_test.py           # Standalone camera feed test with clean 'q' exit
├── live_detect.py           # Main Phase 1 live detection application
└── README.md                # Documentation and troubleshooting guide
```

---

## 🚀 Setup Instructions

### 1. Prerequisites
- **macOS** with Apple Silicon (M1/M2/M3/M4)
- **Python 3.10+** (Python 3.11 recommended)

### 2. Virtual Environment Setup
From the project root directory:

```bash
# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate

# Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🧪 Verification & Usage

### Step 1: Run System & Smoke Verification
Before starting live video, run the non-destructive smoke test:

```bash
python test_setup.py
```

This verifies:
1. Python version and native ARM64 Apple Silicon environment.
2. OpenCV and AVFoundation capture backend.
3. PyTorch and Apple Silicon MPS (Metal Performance Shaders) acceleration.
4. Ultralytics model loading and weight caching (`yolov8n.pt`).
5. End-to-end CPU & MPS inference latency on synthetic test frames.
6. Non-destructive camera access probe.

---

### Step 2: Test Camera Feed
Verify that your MacBook camera opens properly and responds to keypresses:

```bash
python webcam_test.py
```

- A window titled `Webcam Test` will appear showing your live camera feed and real-time FPS.
- Focus the window and press **`q`** or **`ESC`** to safely release the camera and exit.
- If using an external USB webcam or Continuity Camera:
  ```bash
  python webcam_test.py --camera 1
  ```

---

### Step 3: Launch Live Object Detection
Run the main detection application:

```bash
python live_detect.py
```

#### Command-Line Options:
| Flag | Default | Description |
|---|---|---|
| `--camera` | `0` | Camera device index (`0` for built-in FaceTime HD camera) |
| `--model` | `yolov8n.pt` | Model weights (`yolov8n.pt`, `yolov8s.pt`, `yolo11n.pt`) |
| `--device` | `cpu` | Device: `cpu` (default, maximum stability) or `mps` (Metal) |
| `--conf` | `0.40` | Initial confidence detection threshold |
| `--width` | `1280` | Target frame capture width |
| `--height` | `720` | Target frame capture height |
| `--headless`| `False` | Run single-frame capture & test without opening a GUI window |

Example with Apple Silicon Metal acceleration:
```bash
python live_detect.py --device mps --conf 0.35
```

---

## 🎮 Keyboard Controls

While the live detection window is focused, you can interact using the following keys:

| Key | Action |
|---|---|
| **`Q`** or **`ESC`** | Safely quit the application and release the camera |
| **`M`** | Toggle inference device on-the-fly between **CPU** and **MPS** |
| **`+`** / **`=`** | Increase confidence threshold (+0.05) |
| **`-`** / **`_`** | Decrease confidence threshold (-0.05) |
| **`S`** | Capture and save a timestamped annotated image to `snapshots/` |

---

## 📦 Model Capabilities & Known Limitations

1. **Pretrained COCO Classes:**
   - The default model (`yolov8n.pt`) is pretrained on the **MS COCO dataset**, which contains 80 standard object categories.
   - Common detectable objects in shipping/desk environments include: `backpack`, `suitcase`, `handbag`, `bottle`, `cup`, `laptop`, `mouse`, `keyboard`, `cell phone`, `book`, `chair`.

2. **Parcel / Cardboard Box Detection:**
   - **Important:** Pretrained COCO models **do not contain a dedicated "cardboard parcel / shipping box" class**.
   - Plain cardboard shipping cartons or delivery packages may be recognized as `suitcase`, `book`, `handbag`, or not detected if textureless.
   - *Phase 1 focuses on establishing the vision pipeline and hardware compatibility.* Fine-tuning or training custom YOLO weights on logistics packaging datasets is planned for later phases.

3. **Phase 1 Boundary:**
   - This phase is strictly limited to real-time object detection and verification.
   - Dimension estimation (ArUco / depth bounding), FastAPI REST API, React web frontend, and 3D virtual warehouse visualization are explicitly deferred to later phases.

---

## 🛠 macOS Troubleshooting

### 1. Camera Access Denied / Black Screen
macOS enforces strict sandboxing for camera access:
- If the terminal or IDE does not have camera permissions, OpenCV cannot read frames.
- **Fix:**
  1. Open **System Settings** > **Privacy & Security** > **Camera**.
  2. Ensure your terminal app (Terminal, iTerm2, Antigravity IDE, etc.) is toggled **ON**.
  3. If permissions were newly granted, restart the terminal session.

### 2. Camera In-Use (Device Locked)
- If FaceTime, Zoom, Microsoft Teams, Photo Booth, or a browser is actively using the camera, OpenCV may fail to open device 0.
- **Fix:** Close any applications holding an active lock on the built-in camera.

### 3. Model Weights Download Failure
- On first launch, Ultralytics downloads `yolov8n.pt` (~6.2 MB) from GitHub releases.
- If behind a strict proxy or offline, download `yolov8n.pt` manually and place it into the root directory.

### 4. Apple Silicon MPS vs CPU
- **CPU (Default):** Extremely fast on M2 (~18–25 ms per frame for YOLOv8n) with zero GPU warmup overhead and maximum compatibility.
- **MPS (Metal Performance Shaders):** Uses the Apple Silicon GPU. First frame has slight shader compilation overhead (~1-2 seconds), followed by high-throughput inference.

---

## 📐 Phase 2.1: Reference Marker & Camera Calibration [VERIFIED PASS]

Phase 2.1 establishes the optical reference and visual scaling foundation:
- **Status:** **LIVE DETECTION VERIFIED (PASS)**. Marker `#23` (`DICT_6X6_250`) is actively detected in real time by the MacBook Air FaceTime HD camera with sub-pixel corner refinement.
- **Physical Calibration Note:** Full camera intrinsic calibration and metric centimeter accuracy remain **PENDING PHYSICAL REFERENCE VERIFICATION**. All live measurements are reported strictly in **pixels (`px`)** until verified against a physical measurement tool.
- **ArUco Marker Generation:** Generates reference markers with white quiet-zone margins (printable sheet `660x730 px` and phone screen-optimized `820x820 px`, plus `view_marker.html`).
- **Sub-Pixel Marker Detection:** Extracts corners with sub-pixel refinement (`cv2.cornerSubPix`) and computes real-time side lengths, width, and height in **pixels (`px`)**.
- **Calibration Checkerboard Preparation:** Generates a 9x6 checkerboard pattern (8x5 interior corners) and provides a non-fabricating calibration workflow requiring at least 10 valid captures before computing intrinsic matrices.
- **Strict Measurement Policy:** **All reported dimensions remain in pixels** until physical scale is measured with a verified tool.

### Phase 2.1 Usage:

#### 1. Generate Printable & Screen Markers:
```bash
python generate_marker.py --checkerboard
```
Outputs:
- `markers/aruco_marker_id23_DICT_6X6_250.png`: Printable sheet with documentation label.
- `markers/aruco_marker_id23_DICT_6X6_250_screen.png`: Screen/phone display optimized (160px full white quiet zone).
- `markers/view_marker.html`: Interactive browser viewer (`open markers/view_marker.html`).
- `markers/checkerboard_calibration_pattern.png`: Printable calibration sheet for camera distortion correction.

#### 2. Run Automated Marker & Calibration Tests:
```bash
python test_aruco.py
```
Verifies all 10 OpenCV ArUco dictionaries, pure in-memory marker generation/detection, synthetic canvas detection, saved disk file detection, checkerboard corner extraction, and refusal to fabricate calibration without sufficient real frames.

#### 3. Run Live Webcam Marker Detection:
```bash
python calibration_test.py
```
- Hold the generated marker (on your phone screen or paper) in front of your built-in FaceTime HD camera.
- The HUD shifts to bright neon green **`[ MARKER #23 DETECTED ]`** with live pixel dimensions and diagnostics.
- **Keyboard Controls in `calibration_test.py`:**
  - **`Q`** / **`ESC`**: Quit and safely release the camera.
  - **`S`**: Save an annotated snapshot to `snapshots/`.
  - **`D`**: Cycle active dictionary (`DICT_6X6_250` → `DICT_4X4_50` → `DICT_5X5_100`).
  - **`C`**: Capture a calibration frame to `calibration_frames/` (validates checkerboard corners).

#### 4. Hardware Reference Metadata Note:
Apple's published dimensions for the 13-inch MacBook Air M2 (`30.41 cm` W x `21.50 cm` D x `1.13 cm` H) are documented in [`src/config.py`](file:///Users/afnankhan/Downloads/virtual-logistics/src/config.py) for provisional comparison only and are **never** used as ground truth or used to force camera results.

---

## 📏 Phase 2.2: Laptop Dimension Estimation & Robust Boundary Extraction

Phase 2.2 implements planar homography and oriented bounding box estimation to measure laptop footprint dimensions:
- **Strict Separation of Observations:** Raw pixel metrics (`length_px`, `width_px`, `aspect_ratio`) are tracked independently from conditional metric dimensions (`estimated_length_cm`, `estimated_width_cm`).
- **Padded YOLO ROI Search:** Constrains edge and silhouette segmentation strictly to the selected laptop bounding box padded by 8%, preventing background clutter and table objects from interfering.
- **Canonical Corner Ordering:** Deterministically orders quadrilateral vertices into canonical clockwise order (`[0: Top-Left, 1: Top-Right, 2: Bottom-Right, 3: Bottom-Left]`). Prevents exponential moving average (EMA) smoothing from averaging mismatched corners.
- **Geometric Plausibility Filtering:** Evaluates candidate quadrilaterals for boundary containment, convexity, area coverage (45%–120%), aspect ratio (1.10–2.60), side symmetry (≤1.35), and orthogonality (60°–120°). Degenerate contours are rejected with status `BOUNDARY_UNSTABLE` and safely fall back to the axis-aligned bounding box.
- **Temporal Smoothing Isolation:** Exponential Moving Average smoothing is applied **only** after a valid quadrilateral is found. Corrupt or ambiguous frames never contaminate the smoothing filter.
- **Temporary Detection Loss Holding Contract:** If detection drops for 1–4 frames (~130ms), the last valid outline is held and labeled explicitly as `STATUS: [ HOLDING_STALE_ESTIMATE ]`. Never presented as a fresh measurement.
- **Coplanarity Safety:** If the reference marker is displayed on a phone, elevated, or tilted, metric dimensions are suppressed with an explicit `NON_COPLANAR_WARNING` to prevent magnification errors.
- **Zero-Fudge Policy:** Manufacturer dimensions are never used as multipliers or fudge factors.

### Phase 2.2 Usage:

#### 1. Run Automated Measurement Tests:
```bash
python test_measurement.py
```
Validates corner ordering invariance (all 24 permutations and rotations), degenerate contour rejection, boundary containment, stale holding contract, smoothing isolation, zero-fudge policy, and homography recovery.

#### 2. Launch Live Laptop Dimension Estimator:
```bash
# Standard uncalibrated (pixel-only mode):
python laptop_measure_test.py

# With verified physical marker size (e.g. 5.0 cm printed marker) on confirmed table plane:
python laptop_measure_test.py --marker-size-cm 5.0 --coplanar
```

#### 3. Keyboard Controls in `laptop_measure_test.py`:
| Key | Action |
|---|---|
| **`Q`** / **`ESC`** | Quit application and safely release camera |
| **`S`** | Capture timestamped annotated snapshot to `snapshots/` |
| **`Space`** | Toggle user coplanarity confirmation (table placement) |
| **`M`** | Toggle YOLO device between CPU and Apple Silicon MPS |
| **`+`** / **`=`** | Increase YOLO detection confidence threshold (+0.05) |
| **`-`** / **`_`** | Decrease YOLO detection confidence threshold (-0.05) |
| **`Y`** | Toggle raw YOLO bounding box and detection overlay |

---

## 🌐 VisionLogix — Web Application & Virtual Warehouse Dashboard

VisionLogix transforms the computer vision pipeline into a real-time logistics operations dashboard:
- **FastAPI Backend:** High-performance REST API, asynchronous telemetry, and multipart MJPEG live camera stream.
- **Real-Time WebSocket Feed:** Zero-latency streaming of object detection telemetry, bounding boxes, and system metrics.
- **Three.js Interactive 3D Warehouse:** Interactive 3D logistics hub visualizing automated shelf allocations, item dimensions, and warehouse capacity.
- **Live Stream Controls:** Start, Stop, and Restart camera hardware on-the-fly, with support for built-in FaceTime HD camera and Continuity Camera.
- **Snapshots Gallery:** Capture annotated snapshots with one click, saved with metadata and retrievable directly from the dashboard.

### Quick Start:

```bash
# Start the VisionLogix dashboard server
python3 run_web.py --port 8000
```
Open your browser at: **`http://localhost:8000`**

### Running All Automated Tests:
```bash
python3 -m pytest -v
```
Includes 31 tests covering:
- ArUco marker dictionary lookups & generation (`test_aruco.py`)
- Keyboard controls & debouncing (`test_keyboard.py`)
- Homography, boundary containment & metric scaling (`test_measurement.py`)
- FastAPI endpoints, MJPEG streaming & snapshots (`test_web_api.py`)
