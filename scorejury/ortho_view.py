"""
Orthographic replay scene — plan, elevation and end view of the goal + ball.

Pure geometry (no Qt / no web): `build_scene` turns one EventResult into a small
JSON-safe dict, built once per replay. The Qt widget (ortho_widget.py) and the
React panel (web/src/components/OrthoView.tsx) only scale and draw it.

World frame (metres, same as stereo_config): X → right post, Y up from the
crossbar, Z into the field, goal plane at Z = 0.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from scorejury import stereo_config as cfg

GAA_POST_RADIUS_M = 0.075     # full GAA goal
COMPACT_POST_RADIUS_M = 0.015  # small / test goal

# Senior GAA goal proportions; the compact goal is drawn as a scaled copy.
GAA_WIDTH_M = 6.5
GAA_BAR_HEIGHT_M = 2.5
GAA_POST_HEIGHT_M = 7.0
GAA_NET_DEPTH_M = 1.2

# Short tracking gaps are bridged so the drawn ball doesn't blink
MAX_GAP_FRAMES = 6


def post_radius(gaa: bool) -> float:
    return GAA_POST_RADIUS_M if gaa else COMPACT_POST_RADIUS_M


def _xyz(p: Any) -> tuple[float, float, float] | None:
    if p is None:
        return None
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    return (x, y, z) if all(map(math.isfinite, (x, y, z))) else None


def _ball_track(frame_xyz: list) -> list[list[float] | None]:
    """Per frame [x, y, z, tracked]; tracked=0 where a short gap was bridged."""
    pts = [_xyz(p) for p in frame_xyz]
    out: list[list[float] | None] = [
        None if p is None else [round(v, 4) for v in p] + [1] for p in pts
    ]
    seen = [i for i, p in enumerate(pts) if p is not None]
    for a, b in zip(seen, seen[1:]):
        if not 1 < b - a <= MAX_GAP_FRAMES + 1:
            continue
        for i in range(a + 1, b):
            t = (i - a) / (b - a)
            out[i] = [
                round(u + (v - u) * t, 4) for u, v in zip(pts[a], pts[b])
            ] + [0]
    return out


def _ball_radius() -> float:
    """The radius the Call used, so the drawing can't disagree with it."""
    return float(cfg.BALL_RADIUS_M)


def _at_line(x: float, half: float, post_r: float) -> str:
    """Gap between the ball's edge and the nearest post's edge."""
    r = _ball_radius()
    inside = half - (abs(x) + r)
    outside = abs(x) - r - (half + 2.0 * post_r)
    if inside >= 0.0:
        return f"Ball edge {inside * 100:.0f} cm inside post"
    if outside >= 0.0:
        return f"Ball edge {outside * 100:.0f} cm outside post"
    return "Ball overlaps post"


def _split_proj(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """K and world→camera axes of P = K[R|t]. The world here is left-handed, so
    R is a reflection and cv2.decomposeProjectionMatrix would flip K's signs."""
    M = P[:, :3]
    z = M[2] / np.linalg.norm(M[2])
    cx, cy = float(M[0] @ z), float(M[1] @ z)
    x, y = M[0] - cx * z, M[1] - cy * z
    fx, fy = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    return K, np.array([x / fx, y / fy, z])


def _cams_at(cams: list[dict[str, Any]]) -> str:
    if not cams:
        return ""
    z = sum(c["pos"][2] for c in cams) / len(cams)
    return f"Cameras {abs(z) * 100:.0f} cm {'in front of' if z > 0 else 'behind'} posts"


def _cameras(result: Any, top: float, reach: float) -> list[dict[str, Any]]:
    """
    Position, aim and field of view of both cameras, read back from the exact
    matrices the 3D used. `fov` is each view's outline of everything the camera
    sees below `top` (out to `reach` for rays that don't climb that high).
    """
    cams = []
    frames = (getattr(result, "frames_l", None), getattr(result, "frames_r", None))
    for side, P, clip in zip("LR", getattr(result, "cam_projs", None) or (), frames):
        K, R = _split_proj(P)
        back = np.linalg.inv(P[:, :3])
        pos = -back @ P[:, 3]
        w, h = (clip[0].shape[1], clip[0].shape[0]) if clip else (2 * K[0, 2], 2 * K[1, 2])

        def ray_end(u: float, v: float) -> np.ndarray:
            d = back @ np.array([u, v, 1.0])
            d /= np.linalg.norm(d)
            climb = (top - pos[1]) / d[1] if d[1] > 1e-6 else math.inf
            return pos + d * min(climb, reach)

        pts = np.array([pos, *(ray_end(u, v) for u, v in ((0, 0), (w, 0), (w, h), (0, h)))])
        fov = {}
        for view, axes in (("front", [0, 1]), ("end", [2, 1]), ("plan", [0, 2])):
            hull = cv2.convexHull(pts[:, axes].astype(np.float32), returnPoints=False)
            fov[view] = [[round(float(c), 4) for c in pts[i]] for i in hull.ravel()]
        up = R[:, 1]  # world up, seen from the camera
        cams.append({
            "side": side,
            "pos": [round(float(c), 4) for c in pos],
            "aim": [round(float(c), 4) for c in ray_end(K[0, 2], K[1, 2])],
            "fov": fov,
            "tilt": round(math.degrees(math.asin(float(np.clip(up[2], -1, 1))))),
            "roll": round(math.degrees(math.atan2(-up[0], -up[1]))),
        })
    return cams


def build_scene(result: Any, *, baseline_m: float, gaa: bool) -> dict[str, Any]:
    """Everything the plan / elevation / end views need for one replay."""
    width = float(getattr(result, "call_baseline_m", 0.0) or 0.0) or float(baseline_m)
    half = width / 2.0
    post_r = post_radius(gaa)
    k = width / GAA_WIDTH_M
    ground_y = -GAA_BAR_HEIGHT_M * k
    post_top = (GAA_POST_HEIGHT_M - GAA_BAR_HEIGHT_M) * k
    net = GAA_NET_DEPTH_M * k

    ball = _ball_track(getattr(result, "frame_xyz", None) or [])
    seen = [p for p in ball if p is not None]
    # [frame, x, y, z] — drawn up to the current frame
    trail = [[i, *p[:3]] for i, p in enumerate(ball) if p is not None]

    cross = None
    summary = "Did not cross the line"
    hit = _xyz(getattr(result, "crossing_xyz", None))
    if hit is not None:
        fi = getattr(result, "crossing_frame_i", None)
        from_image = bool(getattr(result, "from_2d_bar", False))
        at = ball[fi] if fi is not None and 0 <= fi < len(ball) else None
        # An image-only call has no height unless 3D saw the ball that frame
        y = None if from_image and at is None else round(hit[1], 4)
        mark = getattr(result, "mark_frame_i", None)
        doubt = getattr(result, "cross_doubt_m", None)
        speed = getattr(result, "speed_ms", None)
        cross = {
            "x": round(hit[0], 4),
            "y": y,
            "from_image": from_image,
            "frame": mark if mark is not None else fi,
            # How far off it may be, sideways (19 times in 20), and how fast it went
            "doubt": None if doubt is None else round(2.0 * float(doubt), 4),
            "speed_kmh": None if speed is None else round(3.6 * float(speed)),
        }
        if y is not None and fi is not None:
            # Thread the trail through the ring: before this frame's sample if it
            # is already past the line, after it if the ball was still coming
            k = fi if at is not None and at[2] <= 0.0 else fi + 1
            i = sum(1 for q in trail if q[0] < k)
            trail.insert(i, [fi, cross["x"], y, 0.0])
        summary = _at_line(hit[0], half, post_r)
    elif getattr(result, "hit_post", False):
        summary = "Came back off the post"
    elif not seen:
        summary = "No 3D ball track"
    elif getattr(result, "banner", "") == "NO CALL":
        summary = "Not seen well enough to call"

    # Fit goal + path on the sheet; caps stop one bad 3D point shrinking it all
    pad = max(1.5 * _ball_radius(), 0.05 * width)
    xs = [p[0] for p in seen] + ([cross["x"]] if cross else [])
    ys = [p[1] for p in seen]
    zs = [p[2] for p in seen]
    post_out = half + 2.0 * post_r
    bounds = {
        "x0": max(min([-post_out, *xs]), -1.5 * width) - pad,
        "x1": min(max([post_out, *xs]), 1.5 * width) + pad,
        "y0": ground_y - 0.4 * pad,
        "y1": min(max([post_top, *ys]), 2.5 * width) + pad,
        "z0": max(min([-net, *zs]), -width) - pad,
        "z1": min(max([0.25 * width, *zs]), 1.5 * width) + pad,
    }
    cams = _cameras(result, bounds["y1"], 4.0 * width)
    return {
        "gaa": bool(gaa),
        "width": width,
        "half": half,
        "post_r": post_r,
        "ball_r": _ball_radius(),
        "ground_y": ground_y,
        "post_top": post_top,
        "net": net,
        "bounds": {key: round(v, 4) for key, v in bounds.items()},
        "ball": ball,
        "trail": trail,
        "cross": cross,
        "hit_post": bool(getattr(result, "hit_post", False)),
        "summary": summary,
        "cams": cams,
        "cams_at": _cams_at(cams),
    }
