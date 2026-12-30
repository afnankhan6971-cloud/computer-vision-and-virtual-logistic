import atexit
import math
import threading
import time

from vision_utils import get_available_models, open_camera  # sets OpenCV env vars first

import cv2
import numpy as np
# pyrefly: ignore[missing-import]
from flask import Flask, Response, jsonify, render_template, request
from ultralytics import YOLO

app = Flask(__name__)

# Model Registry
AVAILABLE_MODELS = get_available_models()
DEFAULT_KEY = "coco_trained" if "coco_trained" in AVAILABLE_MODELS else "yolo11n"
current_model_key = DEFAULT_KEY
active_model_path = AVAILABLE_MODELS[DEFAULT_KEY]["path"]
active_model_name = AVAILABLE_MODELS[DEFAULT_KEY]["name"]

print(f"Loading initial YOLO model: {active_model_name} ({active_model_path})...", flush=True)
model = YOLO(active_model_path)
model_lock = threading.Lock()
switch_lock = threading.Lock()
print("Model loaded successfully.", flush=True)

# Global runtime state
state = {
    "conf_threshold": 0.45,
    "flip": True,
    "show_boxes": True,
    "show_labels": True,
    "current_detections": [],
    "fps": 0.0,
    "inference_time_ms": 0.0,
    "frame_count": 0,
    "model_key": current_model_key,
    "model_name": active_model_name,
    "camera_online": False,
    "start_time": time.time(),
}
state_lock = threading.Lock()

# Color generator for detected classes
CLASS_COLORS = {
    "person": (0, 230, 255),       # Neon Cyan
    "laptop": (255, 90, 180),      # Hot Pink / Purple
    "keyboard": (0, 255, 128),     # Emerald Green
    "mouse": (255, 170, 0),        # Amber Gold
    "cell phone": (180, 100, 255), # Violet
    "bottle": (50, 150, 255),      # Sky Blue
    "chair": (255, 110, 80),       # Coral
    "book": (240, 240, 60),        # Canary Yellow
    "cup": (255, 150, 50),         # Tangerine
}


def get_color_for_class(class_name):
    if class_name in CLASS_COLORS:
        return CLASS_COLORS[class_name]
    h = hash(class_name)
    return ((h * 57) % 200 + 55, (h * 97) % 200 + 55, (h * 137) % 200 + 55)


class CameraStream:
    """Background webcam capture thread with automatic reconnect."""

    def __init__(self):
        self.lock = threading.Lock()
        self.running = True
        self.current_frame = None
        self.camera_ready = False
        self.cap = None
        self._init_camera()

        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def _release_cap(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

    def _init_camera(self):
        try:
            with self.lock:
                self._release_cap()
                self.camera_ready = False

            cap, _ = open_camera()
            with self.lock:
                if not self.running:
                    if cap is not None:
                        cap.release()
                    return
                if cap is not None:
                    self.cap = cap
                    self.camera_ready = True
                else:
                    self.camera_ready = False
        except Exception as e:
            print(f"Camera initialization warning: {e}", flush=True)
            with self.lock:
                self.camera_ready = False

    def _capture_loop(self):
        last_retry = time.time()
        consecutive_failures = 0

        while self.running:
            with self.lock:
                cap = self.cap
                ready = self.camera_ready

            if not ready or cap is None or not cap.isOpened():
                if time.time() - last_retry > 2.5:
                    last_retry = time.time()
                    self._init_camera()
                    consecutive_failures = 0
                time.sleep(0.1)
                continue

            success, frame = cap.read()
            if success and frame is not None and frame.size > 0:
                consecutive_failures = 0
                with self.lock:
                    self.current_frame = frame
                    self.camera_ready = True
            else:
                consecutive_failures += 1
                if consecutive_failures >= 15:
                    with self.lock:
                        self._release_cap()
                        self.current_frame = None
                        self.camera_ready = False
                    consecutive_failures = 0
                time.sleep(0.02)

    def get_frame(self):
        with self.lock:
            if self.camera_ready and self.current_frame is not None:
                return self.current_frame.copy(), True

        # Generate standby placeholder frame so video stream never blocks
        h, w = 720, 1280
        placeholder = np.zeros((h, w, 3), dtype=np.uint8)
        placeholder[:] = (12, 18, 30)
        cv2.rectangle(placeholder, (30, 30), (w - 30, h - 30), (0, 240, 255), 1)
        cv2.putText(
            placeholder,
            "VisionLive AI - Connecting Camera...",
            (w // 2 - 280, h // 2 - 10),
            cv2.FONT_HERSHEY_DUPLEX,
            0.9,
            (0, 240, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            placeholder,
            "Please ensure webcam is connected and not locked by another window",
            (w // 2 - 340, h // 2 + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (148, 163, 184),
            1,
            cv2.LINE_AA,
        )
        return placeholder, False

    def stop(self):
        self.running = False
        with self.lock:
            self.camera_ready = False
            self._release_cap()


camera = CameraStream()
atexit.register(camera.stop)


def _draw_detection(frame, x1, y1, x2, y2, c_name, conf_val, show_boxes, show_labels):
    """Draw bounding box and clamped label badge inside frame bounds."""
    frame_h, frame_w = frame.shape[:2]
    color = get_color_for_class(c_name)

    if show_boxes:
        corner_len = min(24, max(8, (x2 - x1) // 3), max(8, (y2 - y1) // 3))
        th = 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, th, cv2.LINE_AA)
        cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, th, cv2.LINE_AA)
        cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, th, cv2.LINE_AA)
        cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, th, cv2.LINE_AA)
        cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, th, cv2.LINE_AA)
        cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, th, cv2.LINE_AA)
        cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, th, cv2.LINE_AA)
        cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, th, cv2.LINE_AA)

    if show_labels:
        label = f"{c_name.upper()} {conf_val * 100:.0f}%"
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 0.5
        thickness = 1
        (tw, th_txt), _ = cv2.getTextSize(label, font, font_scale, thickness)
        badge_w = tw + 12
        badge_h = th_txt + 10

        badge_x1 = max(0, min(x1, frame_w - badge_w))
        badge_x2 = min(frame_w, badge_x1 + badge_w)
        if y1 >= badge_h:
            badge_y1 = y1 - badge_h
            badge_y2 = y1
        else:
            badge_y1 = max(0, y1)
            badge_y2 = min(frame_h, badge_y1 + badge_h)

        cv2.rectangle(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), (10, 20, 35), -1)
        cv2.rectangle(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), color, 1)
        cv2.putText(
            frame,
            label,
            (badge_x1 + 6, badge_y2 - 5),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )


def generate_frames():
    prev_time = time.time()

    while True:
        frame, is_live = camera.get_frame()

        with state_lock:
            state["camera_online"] = is_live
            flip = state["flip"]
            conf = state["conf_threshold"]
            show_boxes = state["show_boxes"]
            show_labels = state["show_labels"]

        if is_live:
            if flip:
                frame = cv2.flip(frame, 1)

            t_start = time.perf_counter()
            with model_lock:
                results = model(frame, conf=conf, verbose=False)
            t_infer = (time.perf_counter() - t_start) * 1000

            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 0.001)
            prev_time = curr_time

            detections = []
            result = results[0]
            for box, confidence, class_id in zip(
                result.boxes.xyxy, result.boxes.conf, result.boxes.cls
            ):
                x1, y1, x2, y2 = map(int, box[:4])
                c_id = int(class_id)
                c_name = result.names[c_id]
                conf_val = float(confidence)

                detections.append({
                    "class": c_name,
                    "confidence": round(conf_val, 2),
                    "box": [x1, y1, x2, y2],
                })
                _draw_detection(frame, x1, y1, x2, y2, c_name, conf_val, show_boxes, show_labels)

            with state_lock:
                state["fps"] = round(fps, 1)
                state["inference_time_ms"] = round(t_infer, 1)
                state["current_detections"] = detections
                state["frame_count"] += 1
        else:
            prev_time = time.time()
            with state_lock:
                state["fps"] = 0.0
                state["inference_time_ms"] = 0.0
                state["current_detections"] = []
            time.sleep(0.04)

        ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ret:
            continue

        frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


@app.route("/")
def index():
    with state_lock:
        ctx = {
            "model_name": state["model_name"],
            "model_key": state["model_key"],
            "available_models": AVAILABLE_MODELS,
            "conf_percent": int(round(state["conf_threshold"] * 100)),
            "flip": state["flip"],
            "show_boxes": state["show_boxes"],
            "show_labels": state["show_labels"],
        }
    return render_template("index.html", **ctx)


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/stats")
def api_stats():
    with state_lock:
        return jsonify({
            "fps": state["fps"],
            "inference_time_ms": state["inference_time_ms"],
            "detections": state["current_detections"],
            "count": len(state["current_detections"]),
            "conf_threshold": state["conf_threshold"],
            "flip": state["flip"],
            "show_boxes": state["show_boxes"],
            "show_labels": state["show_labels"],
            "model_key": state["model_key"],
            "model_name": state["model_name"],
            "camera_online": state["camera_online"],
            "uptime_seconds": int(time.time() - state["start_time"]),
        })


@app.route("/api/models")
def api_models():
    with state_lock:
        curr_key = state["model_key"]
    return jsonify({"current": curr_key, "models": AVAILABLE_MODELS})


@app.route("/api/switch_model", methods=["POST"])
def api_switch_model():
    global model
    data = request.get_json(force=True, silent=True) or {}
    key = data.get("model")
    if not isinstance(key, str) or key not in AVAILABLE_MODELS:
        return jsonify({"status": "error", "message": f"Model '{key}' not found"}), 400

    target = AVAILABLE_MODELS[key]
    print(f"Switching model to: {target['name']} ({target['path']})...", flush=True)
    with switch_lock:
        try:
            new_model = YOLO(target["path"])
        except Exception as exc:
            return jsonify({"status": "error", "message": f"Failed to load model: {exc}"}), 500

        with model_lock:
            model = new_model

        with state_lock:
            state["model_key"] = key
            state["model_name"] = target["name"]

    return jsonify({"status": "success", "model_key": key, "model_name": target["name"]})


@app.route("/api/settings", methods=["POST"])
def api_settings():
    data = request.get_json(force=True, silent=True)
    if not isinstance(data, dict):
        return jsonify({"status": "error", "message": "Invalid JSON payload"}), 400

    if "conf" in data:
        try:
            conf_val = float(data["conf"])
        except (TypeError, ValueError):
            return jsonify({"status": "error", "message": "Invalid 'conf' value"}), 400
        if not math.isfinite(conf_val):
            return jsonify({"status": "error", "message": "Non-finite 'conf' value"}), 400
        conf_val = max(0.01, min(1.0, conf_val))
    else:
        conf_val = None

    with state_lock:
        if conf_val is not None:
            state["conf_threshold"] = conf_val
        if "flip" in data:
            state["flip"] = bool(data["flip"])
        if "show_boxes" in data:
            state["show_boxes"] = bool(data["show_boxes"])
        if "show_labels" in data:
            state["show_labels"] = bool(data["show_labels"])
        return jsonify({
            "status": "success",
            "settings": {
                "conf": state["conf_threshold"],
                "flip": state["flip"],
                "show_boxes": state["show_boxes"],
                "show_labels": state["show_labels"],
            },
        })


if __name__ == "__main__":
    print("=============================================================", flush=True)
    print("  YOLO Vision Web Server running at: http://localhost:5000", flush=True)
    print(f"  Active Model: {active_model_name}", flush=True)
    print("=============================================================", flush=True)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
