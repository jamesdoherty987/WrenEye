#!/usr/bin/env python3
"""
Check whether Scorejury's capture mode keeps the lens FOV.

OV9281 datasheet: 70° H @ 1280×800. VGA 640×480 is often a *center crop*
(not binning) → roughly half the FOV. That would explain needing a huge
upward tilt to see the near post.

  python tools/fov_check.py --device 0
  python tools/fov_check.py --device 2 --out-dir /tmp/fov

Compare the two JPEGs: if 640×480 looks zoomed-in vs 1280×800, FOV is cropped.
LIVE / Align show the full *captured* frame (letterboxed) — they do not crop
further; the loss is at open time if we request 640×480.
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
import time
from pathlib import Path

import cv2

# Datasheet numbers from scorejury.toml [lens]
FULL_W, FULL_H = 1280, 800
HFOV_FULL = 70.0
VFOV_FULL = 47.3
# Previous Scorejury default (center crop) — compare against full sensor
APP_W, APP_H = 640, 480


def open_cap(spec: str) -> cv2.VideoCapture:
    if platform.system() == "Linux":
        src = int(spec) if spec.isdigit() else spec
        return cv2.VideoCapture(src, cv2.CAP_V4L2)
    src = int(spec) if spec.isdigit() else spec
    return cv2.VideoCapture(src)


def configure(cap: cv2.VideoCapture, w: int, h: int) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    cap.set(cv2.CAP_PROP_FOURCC, fourcc)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(w))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(h))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)


def grab(cap: cv2.VideoCapture, tries: int = 40):
    for _ in range(tries):
        ok, frame = cap.read()
        if ok and frame is not None and getattr(frame, "size", 0) > 0:
            return frame
        time.sleep(0.03)
    return None


def est_fov(cap_w: int, cap_h: int) -> tuple[float, float, str]:
    """
    Rough FOV if the mode is a centered crop of the full sensor.
    (Binning/scale would keep ~full FOV — numbers then stay near 70/47.)
    """
    # Fraction of sensor used (crop assumption)
    fx = min(1.0, cap_w / float(FULL_W))
    fy = min(1.0, cap_h / float(FULL_H))
    # Angular size of a centered window ≈ 2*atan(fx*tan(H/2))
    def crop_angle(full_deg: float, frac: float) -> float:
        half = math.radians(full_deg) * 0.5
        return math.degrees(2.0 * math.atan(frac * math.tan(half)))

    hfov = crop_angle(HFOV_FULL, fx)
    vfov = crop_angle(VFOV_FULL, fy)
    note = "assumes center-crop (OV9281 VGA is cropping in datasheet)"
    if abs(fx - 1.0) < 0.02 and abs(fy - 1.0) < 0.02:
        note = "full sensor → datasheet FOV"
    return hfov, vfov, note


def grab_mode(device: str, w: int, h: int):
    cap = open_cap(device)
    if not cap.isOpened():
        return None, "open failed"
    configure(cap, w, h)
    frame = grab(cap)
    got_w = got_h = 0
    if frame is not None:
        got_h, got_w = frame.shape[:2]
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    fourcc_s = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4))
    cap.release()
    if frame is None:
        return None, f"no frames at requested {w}×{h}"
    return (frame, got_w, got_h, fourcc_s), "ok"


def main() -> int:
    p = argparse.ArgumentParser(description="Compare FOV at Scorejury vs full resolution")
    p.add_argument("--device", required=True, help="Index or /dev/videoN")
    p.add_argument(
        "--out-dir",
        default="exports/stereo/fov_check",
        help="Folder for comparison JPEGs",
    )
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Device {args.device!r}")
    print(f"Datasheet full: {FULL_W}×{FULL_H}  HFOV≈{HFOV_FULL}°  VFOV≈{VFOV_FULL}°")
    print(f"Scorejury open:   {APP_W}×{APP_H}  (DEFAULT_CAM_W/H)\n")

    results = []
    for label, tw, th in (
        ("scorejury", APP_W, APP_H),
        ("full", FULL_W, FULL_H),
    ):
        print(f"Trying {label} request {tw}×{th} …")
        got, status = grab_mode(args.device, tw, th)
        if got is None:
            print(f"  FAIL — {status}")
            results.append(None)
            continue
        frame, gw, gh, fourcc_s = got
        hfov, vfov, note = est_fov(gw, gh)
        path = out / f"{label}_{gw}x{gh}.jpg"
        cv2.imwrite(str(path), frame)
        print(f"  got {gw}×{gh}  fourcc={fourcc_s!r}")
        print(f"  if center-crop → HFOV≈{hfov:.1f}°  VFOV≈{vfov:.1f}°  ({note})")
        print(f"  wrote {path}")
        results.append((gw, gh, hfov, vfov, path))

    print()
    if results[0] and results[1]:
        w0, h0, *_ = results[0]
        w1, h1, *_ = results[1]
        if w0 < w1 or h0 < h1:
            print(
                "Look at the two JPEGs side by side (same aim).\n"
                "  • If scorejury_*.jpg is ZOOMED vs full_*.jpg → FOV is cropped;\n"
                "    fix is open at 1280×800 (or 640×400 binning if the UVC\n"
                "    firmware exposes it), not tilt harder.\n"
                "  • If they show the SAME scene width → FOV is kept (scaled);\n"
                "    then tilt is geometry (near post + sideways mount), not crop."
            )
        else:
            print("Both modes returned the same size — cam may ignore size requests.")
    print(
        "\nNote: with cameras_sideways + 90° rotate, sensor HFOV becomes the\n"
        "upright image's vertical FOV. LIVE letterboxes; it does not crop FOV."
    )
    return 0 if any(results) else 1


if __name__ == "__main__":
    sys.exit(main())
