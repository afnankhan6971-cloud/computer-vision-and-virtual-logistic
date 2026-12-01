#!/usr/bin/env python3
"""VisionLogix Web Application Entrypoint.

Starts the FastAPI server with real-time video streaming, WebSocket telemetry,
and interactive 3D warehouse dashboard.
"""

import argparse
import sys
import uvicorn

def parse_args():
    parser = argparse.ArgumentParser(description="VisionLogix — Virtual Logistics Dashboard Server")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Server port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    return parser.parse_args()

def main():
    args = parse_args()
    print("\n" + "=" * 74)
    print("  🚀 VISIONLOGIX — VIRTUAL LOGISTICS DASHBOARD")
    print("=" * 74)
    print(f"  • Local Dashboard URL:    http://{args.host}:{args.port}")
    print(f"  • API Documentation:      http://{args.host}:{args.port}/docs")
    print(f"  • Live Video Stream:      http://{args.host}:{args.port}/api/camera/stream")
    print(f"  • Real-Time Telemetry WS: ws://{args.host}:{args.port}/ws/telemetry")
    print("=" * 74)
    print("  Press Ctrl+C to safely shut down the server.\n")

    uvicorn.run(
        "src.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )

if __name__ == "__main__":
    main()
