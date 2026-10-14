#!/usr/bin/env python3
"""ArUco Marker & Calibration Pattern Generator for Phase 2.1.

Generates:
1. Printable ArUco reference marker with quiet-zone border and documentation.
2. Printable camera calibration checkerboard pattern.
"""

import argparse
from pathlib import Path
import sys
import cv2

from src.aruco_utils import generate_marker, generate_checkerboard, ARUCO_DICTIONARIES


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate printable ArUco markers and camera calibration patterns."
    )
    parser.add_argument(
        "--id",
        type=int,
        default=23,
        help="ArUco marker identifier integer (default: 23)",
    )
    parser.add_argument(
        "--dict",
        type=str,
        default="DICT_6X6_250",
        choices=list(ARUCO_DICTIONARIES.keys()),
        help="ArUco predefined dictionary (default: DICT_6X6_250)",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=500,
        help="Marker square pixel dimension (default: 500 px)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="markers",
        help="Directory to save generated marker images (default: markers/)",
    )
    parser.add_argument(
        "--checkerboard",
        action="store_true",
        help="Also generate a camera calibration checkerboard pattern",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 68)
    print("  VIRTUAL LOGISTICS — PHASE 2.1 ARUCO MARKER GENERATOR")
    print("=" * 68)

    # 1. Generate ArUco Marker
    marker_bgr = generate_marker(
        marker_id=args.id,
        dict_name=args.dict,
        size_px=args.size,
        margin_px=60,
        add_label=True,
    )
    marker_filename = f"aruco_marker_id{args.id}_{args.dict}.png"
    marker_path = out_dir / marker_filename
    cv2.imwrite(str(marker_path), marker_bgr)
    h, w = marker_bgr.shape[:2]

    print(f"\n[✔] ArUco Marker Generated:")
    print(f"  • File Path:   {marker_path.resolve()}")
    print(f"  • Dictionary:  {args.dict}")
    print(f"  • Marker ID:   {args.id}")
    print(f"  • Image Size:  {w}x{h} px (Marker Core: {args.size}x{args.size} px)")
    print(f"  • Note:        Print on paper OR display full-screen on a phone/tablet.")
    print(f"                 All detections are reported in pixels until physical scale is measured.")

    # 2. Generate Checkerboard Pattern if requested or by default
    if args.checkerboard:
        checker_img = generate_checkerboard(cols=9, rows=6, square_size_px=70)
        checker_path = out_dir / "checkerboard_calibration_pattern.png"
        cv2.imwrite(str(checker_path), checker_img)
        ch, cw = checker_img.shape[:2]
        print(f"\n[✔] Calibration Checkerboard Generated:")
        print(f"  • File Path:   {checker_path.resolve()}")
        print(f"  • Layout:      9x6 squares (8x5 interior corners)")
        print(f"  • Dimensions:  {cw}x{ch} px")

    print("\n" + "=" * 68 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
