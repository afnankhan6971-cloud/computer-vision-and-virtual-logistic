#!/usr/bin/env python3
"""Webcam Test Script for Virtual Logistics Phase 1.

Opens the MacBook camera, displays a live preview with an FPS counter,
and exits safely when 'q' or 'ESC' is pressed.
"""

import argparse
import logging
import sys
import time
import cv2

from src.camera import CameraManager, CameraError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("webcam_test")


def parse_args():
    parser = argparse.ArgumentParser(description="MacBook Webcam Test for Virtual Logistics")
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0 for built-in FaceTime HD camera)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Target video width (default: 1280)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Target video height (default: 720)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional maximum frames to capture before auto-exiting (0 = unlimited / wait for 'q')",
    )
    return parser.parse_args()


def run_webcam_test(camera_index: int = 0, width: int = 1280, height: int = 720, max_frames: int = 0):
    camera = CameraManager(camera_index=camera_index, target_width=width, target_height=height)

    try:
        print("\n" + "=" * 60)
        print("  VIRTUAL LOGISTICS - WEBCAM TEST")
        print("  Press 'q' or 'ESC' in the video window to exit.")
        print("=" * 60 + "\n")

        cap = camera.start(warmup_frames=5)
        window_name = f"Webcam Test (Camera Index: {camera_index}) - Press 'q' to Exit"

        # Try creating named window
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        except cv2.error as e:
            logger.warning(f"GUI display not supported in this environment: {e}")
            logger.info("Performing headless frame grab test...")
            ret, frame = camera.read_frame()
            if ret and frame is not None:
                h, w = frame.shape[:2]
                logger.info(f"Successfully captured frame of shape {w}x{h} (headless mode).")
                cv2.imwrite("webcam_test_frame.jpg", frame)
                logger.info("Saved sample frame to 'webcam_test_frame.jpg'.")
            camera.release()
            return 0

        fps_prev_time = time.perf_counter()
        fps = 0.0
        fps_frame_count = 0
        total_frames = 0

        logger.info("Camera stream running. Focus the video window and press 'q' to stop.")

        while True:
            ret, frame = camera.read_frame()
            if not ret or frame is None:
                logger.error("Failed to retrieve frame from camera stream. Exiting loop.")
                break

            total_frames += 1

            # Calculate FPS
            fps_frame_count += 1
            now = time.perf_counter()
            dt = now - fps_prev_time
            if dt >= 0.5:
                fps = fps_frame_count / dt
                fps_frame_count = 0
                fps_prev_time = now

            # Overlay information
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (10, 10), (320, 80), (20, 24, 28), -1)
            cv2.rectangle(frame, (10, 10), (320, 80), (80, 90, 100), 1)

            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(frame, "MacBook Camera Test", (20, 35), font, 0.6, (0, 255, 200), 2, cv2.LINE_AA)
            status_text = f"Res: {w}x{h} | FPS: {fps:.1f}"
            cv2.putText(frame, status_text, (20, 65), font, 0.5, (230, 230, 230), 1, cv2.LINE_AA)

            # Bottom helper bar
            cv2.rectangle(frame, (0, h - 30), (w, h), (15, 18, 22), -1)
            cv2.putText(frame, "Press 'q' or 'ESC' to exit", (15, h - 10), font, 0.5, (180, 180, 180), 1, cv2.LINE_AA)

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # 27 is ESC
                logger.info("Exit requested by user keypress ('q' / ESC).")
                break

            if max_frames > 0 and total_frames >= max_frames:
                logger.info(f"Reached specified max frames ({max_frames}). Exiting test cleanly.")
                break

    except CameraError as ce:
        logger.error(str(ce))
        return 1
    except KeyboardInterrupt:
        logger.info("Process interrupted by user (Ctrl+C).")
    except Exception as e:
        logger.exception(f"Unexpected error during webcam test: {e}")
        return 1
    finally:
        camera.release()
        logger.info("Camera successfully released. Clean exit.")

    return 0


if __name__ == "__main__":
    args = parse_args()
    sys.exit(
        run_webcam_test(
            camera_index=args.camera,
            width=args.width,
            height=args.height,
            max_frames=args.max_frames,
        )
    )
