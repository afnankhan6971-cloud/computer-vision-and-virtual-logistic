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
        "--margin",
        type=int,
        default=80,
        help="White margin/quiet-zone border width in pixels (default: 80 px)",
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

    # 1. Generate Standard Printable ArUco Marker (with verification metadata label)
    marker_bgr = generate_marker(
        marker_id=args.id,
        dict_name=args.dict,
        size_px=args.size,
        margin_px=args.margin,
        add_label=True,
    )
    marker_filename = f"aruco_marker_id{args.id}_{args.dict}.png"
    marker_path = out_dir / marker_filename
    cv2.imwrite(str(marker_path), marker_bgr)
    h, w = marker_bgr.shape[:2]

    # 2. Generate Screen/Phone-Optimized Marker (extra-wide quiet zone, no text)
    screen_margin = max(120, args.margin * 2)
    screen_marker_bgr = generate_marker(
        marker_id=args.id,
        dict_name=args.dict,
        size_px=args.size,
        margin_px=screen_margin,
        add_label=False,
    )
    screen_filename = f"aruco_marker_id{args.id}_{args.dict}_screen.png"
    screen_path = out_dir / screen_filename
    cv2.imwrite(str(screen_path), screen_marker_bgr)
    sh, sw = screen_marker_bgr.shape[:2]

    # 3. Generate HTML Display Viewer (opens in any browser on Mac, iPad, iPhone)
    html_path = out_dir / "view_marker.html"
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ArUco Marker ID {args.id} ({args.dict})</title>
<style>
  html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    background-color: #FFFFFF;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .marker-container {{
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 40px;
    background: #FFFFFF;
  }}
  img {{
    max-width: min(80vw, 80vh);
    max-height: min(80vw, 80vh);
    object-fit: contain;
    image-rendering: pixelated;
  }}
  .info {{
    margin-top: 18px;
    font-size: 14px;
    color: #444444;
    text-align: center;
  }}
</style>
</head>
<body>
<div class="marker-container">
  <img src="{screen_filename}" alt="ArUco Marker ID {args.id}">
  <div class="info">
    <strong>ArUco Marker #{args.id}</strong> | Dictionary: <code>{args.dict}</code><br>
    Hold 1.5–2 ft from camera. Tilt slightly to avoid glare.
  </div>
</div>
</body>
</html>
"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"\n[✔] 1. Printable ArUco Marker Generated:")
    print(f"  • File Path:       {marker_path.resolve()}")
    print(f"  • Dictionary:      {args.dict}")
    print(f"  • Marker ID:       {args.id}")
    print(f"  • Full Dimensions: {w}x{h} px")
    print(f"  • Marker Core:     {args.size}x{args.size} px")
    print(f"  • Quiet Zone:      {args.margin} px white margin (Top/Left/Right), {args.margin + 70} px (Bottom with label)")

    print(f"\n[✔] 2. Screen-Optimized Marker Generated (for Phone/Tablet):")
    print(f"  • File Path:       {screen_path.resolve()}")
    print(f"  • Full Dimensions: {sw}x{sh} px")
    print(f"  • Quiet Zone:      {screen_margin} px full white border (prevents dark phone bezel interference)")

    print(f"\n[✔] 3. Browser Display Viewer Created:")
    print(f"  • File Path:       {html_path.resolve()}")
    print(f"  • Quick Launch:    open markers/view_marker.html")

    # 4. Generate Checkerboard Pattern if requested
    if args.checkerboard:
        checker_img = generate_checkerboard(cols=9, rows=6, square_size_px=70)
        checker_path = out_dir / "checkerboard_calibration_pattern.png"
        cv2.imwrite(str(checker_path), checker_img)
        ch, cw = checker_img.shape[:2]
        print(f"\n[✔] 4. Calibration Checkerboard Generated:")
        print(f"  • File Path:       {checker_path.resolve()}")
        print(f"  • Layout:          9x6 squares (8x5 interior corners)")
        print(f"  • Dimensions:      {cw}x{ch} px")

    print("\n" + "=" * 68 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
