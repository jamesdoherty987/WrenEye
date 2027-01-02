"""
Event-driven ball pipeline for Scorejury Play.

Live phases (main thread):
  WATCH   → motion only + pre-roll ring
  CONFIRM → YOLO when motion wakes
  RECORD  → buffer clip until ball lost on both cams

Decide runs in a background worker on the finished clip (dets collected
live — no full YOLO re-pass by default) and returns GOAL / WIDE / POST / no_cross (NO GOAL).
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
from queue import Empty, Full, Queue
import cv2
import numpy as np

from scorejury import stereo_plane_calib as plane
from scorejury.ball_circle import refine_track
from scorejury.ball_kalman import BallKalman
from scorejury.cam_orient import load_cam_orient, orient_side
from scorejury.lens_calib import load_lens_calib
from scorejury.motion_finder import ReadyBoxes
from scorejury.flight_fit import Goal, Verdict, judge
from scorejury.sky_motion import (
    SkyMotionDetector,
    box_overlaps_motion,
    is_significant_motion,
)
from scorejury.stereo_calibrate import triangulate_3d

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVENTS_DIR = PROJECT_ROOT / "exports" / "stereo" / "events"
SAVED_DIR = PROJECT_ROOT / "exports" / "stereo" / "saved"

# Defaults (overridden by scorejury.toml via settings.apply_settings)
PRE_ROLL_S = 1.2
LOST_S = 0.8
CONFIRM_ARM_S = 1.4
MIN_TRACK_FRAMES = 6
MAX_BUFFER_S = 12.0
BUFFER_SCALE = 0.5
DEFAULT_IMGSZ = 800
MIN_STEREO_FOR_CALL = 2
# Bump when Call/stereo rules change — shows in decide note so UI isn’t stale
DECIDE_CODE = "smooth-fullball-v21"
# Cap YOLO passes on long clips (OK to be slow / thorough)
MAX_YOLO_PASSES = 240
# Keep the yellow box on brief YOLO / motion misses (offline Call path)
OFFLINE_HOLD_MISSES = 16
OFFLINE_SEARCH_BASE = 220.0
# Moving + ball-like (static still blocked). Soft so dual-cam locks more.
OFFLINE_MOTION_OVERLAP = 0.06
OFFLINE_MOTION_OVERLAP_TRACK = 0.03
OFFLINE_MIN_SPEED_PX = 1.2
OFFLINE_SOFT_CONF = 0.04
# Ignore tiny flicker blobs when deciding "real motion" vs wall noise
OFFLINE_MOTION_MIN_AREA = 45.0
# Firm yellow box after a short consistent trajectory (then backfill early frames)
TRAJ_NEED_FRAMES = 2
TRAJ_MIN_DISP_PX = 10.0
TRAJ_MIN_PATH_PX = 16.0
# Walk motion blobs backward from lock to cover ball entry before YOLO
MOTION_BACKFILL_MAX = 18
# YOLO also runs this many frames either side of any movement
MOTION_PAD_FRAMES = 4
# Crops around movement are all shown to the model at one size: a GPU has to
# prepare afresh for every new size
ROI_IMGSZ = 448
ROI_MAX = 4
MOTION_BACKFILL_GATE_PX = 95.0
# How many top dets per side to try for stereo pairing
STEREO_CAND_TOP = 4
# A sure ball away from a young, unsure track: that track was a shadow or similar
TAKEOVER_CONF = 0.7
TAKEOVER_MARGIN = 0.2
# If last stereo hits approach Z=0 but never sample through, extrapolate Call
APPROACH_Z_MAX_M = 0.35
APPROACH_EXTRAP_T_MAX = 2.5
# 2D line-cross is overruled if 3D has the ball this far (× goal width) in front
BAR_CROSS_MAX_Z_FRAC = 0.2
# Ball moved less than this in both cams → the recorder repeated a picture
REPEAT_FRAME_PX = 2.0
# One-camera sightings this many frames away from the shot aren't the ball
STRAY_GAP_FRAMES = 8
# Limits counted in frames were set on clips this fast; _pace() stretches them
TUNED_FPS = 17.0
# L/R rays missing each other by this many px halves a sample's say in the path
REPROJ_SOFT_PX = 10.0


def _pace(fps: float | None) -> float:
    """How many frames of this clip cover one frame of the clips we tuned on."""
    return max(1.0, float(fps or 0.0) / TUNED_FPS)


class PlayPhase(Enum):
    WATCH = auto()
    CONFIRM = auto()
    RECORD = auto()


class EventCall(str, Enum):
    GOAL = "goal"
    WIDE = "wide"
    POST = "post"          # crossed while overlapping a post (directly above)
    NO_CROSS = "no_cross"
    SHORT = "short"
    BUSY = "busy"


@dataclass
class FrameDet:
    """Optional per-camera detection for one recorded frame (display / decide)."""

    det_l: tuple | None = None  # (cx, cy, conf, xyxy)
    det_r: tuple | None = None


def sync_right_to_left(
    dets: list[FrameDet], times_l: list[float], times_r: list[float],
) -> list[FrameDet]:
    """
    Move each right-camera ball to where it was when the left picture was taken.

    Two USB cameras never fire at exactly the same moment, and a fast ball covers
    a lot of ground in a few ms. Slides along the line to the neighbouring sighting.
    """
    out = list(dets)
    for i, fd in enumerate(dets):
        lag = times_l[i] - times_r[i]
        if fd.det_l is None or fd.det_r is None or abs(lag) < 1e-3:
            continue
        ahead = 1 if lag > 0 else -1
        for j in (i + ahead, i - ahead):  # neighbour on that side, else the other
            if not 0 <= j < len(dets) or dets[j].det_r is None:
                continue
            span = times_r[j] - times_r[i]
            if not 1e-3 < abs(span) < 0.2:
                continue
            k = lag / span
            cx, cy, conf, box = fd.det_r[:4]
            nx, ny, _c, nbox = dets[j].det_r[:4]
            box = np.asarray(box, dtype=np.float64)
            out[i] = FrameDet(
                det_l=fd.det_l,
                det_r=(
                    cx + k * (nx - cx), cy + k * (ny - cy), conf,
                    box + k * (np.asarray(nbox, dtype=np.float64) - box),
                    *fd.det_r[4:],
                ),
            )
            break
    return out


@dataclass
class EventResult:
    call: EventCall
    banner: str
    path_xyz: list[tuple[float, float, float]] = field(default_factory=list)
    # Per-frame 3D in Call/plane frame; None when stereo failed that frame.
    frame_xyz: list[tuple[float, float, float] | None] = field(default_factory=list)
    # Same frames in camera-world (for range HUD); None when no stereo.
    frame_xyz_world: list[tuple[float, float, float] | None] = field(default_factory=list)
    # Precomputed image projections of frame_xyz (cheap replay trail — no re-triangulate)
    frame_uv_l: list[tuple[float, float] | None] = field(default_factory=list)
    frame_uv_r: list[tuple[float, float] | None] = field(default_factory=list)
    crossing_xyz: tuple[float, float, float] | None = None
    crossing_uv_l: tuple[float, float] | None = None
    crossing_uv_r: tuple[float, float] | None = None
    crossing_frame_i: int | None = None  # frame index of stereo Z=0 (both cams)
    mark_frame_i: int | None = None  # first frame that shows the green mark
    n_frames: int = 0
    n_stereo: int = 0
    call_baseline_m: float = 0.0  # mouth width used for the Call
    from_2d_bar: bool = False  # Call from on-screen mouth-line cross, not stereo Z
    call_x_m: float | None = None  # mouth X used for Call (2D or stereo)
    frames_l: list[np.ndarray] = field(default_factory=list)
    frames_r: list[np.ndarray] = field(default_factory=list)
    # Pre-plane-bake copies for Save (K) — no posts/plane burned in
    frames_l_clean: list[np.ndarray] = field(default_factory=list)
    frames_r_clean: list[np.ndarray] = field(default_factory=list)
    dets: list[FrameDet] = field(default_factory=list)
    saved_path: str | None = None
    message: str = ""
    clip_fps: float = 0.0  # source capture rate for replay timing
    confidence: float = 0.0  # 0–100 call confidence
    confidence_note: str = ""
    cam_projs: tuple[np.ndarray, np.ndarray] | None = None  # P1, P2 behind the 3D
    speed_ms: float | None = None  # ball speed at the line
    cross_doubt_m: float | None = None  # how far off the crossing may be, sideways
    hit_post: bool = False


def shrink(frame: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 0.999:
        return frame.copy()
    h, w = frame.shape[:2]
    return cv2.resize(
        frame,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


class PreRoll:
    """Rolling pre-roll of downscaled frames."""

    def __init__(self, seconds: float, fps_guess: float, scale: float) -> None:
        self.scale = scale
        self._seconds = seconds
        n = max(2, int(seconds * max(fps_guess, 10.0)))
        self.left: deque[np.ndarray] = deque(maxlen=n)
        self.right: deque[np.ndarray] = deque(maxlen=n)

    def resize_for_fps(self, fps: float) -> None:
        n = max(2, int(self._seconds * max(fps, 10.0)))
        if self.left.maxlen != n:
            self.left = deque(self.left, maxlen=n)
            self.right = deque(self.right, maxlen=n)

    def push(self, frame_l: np.ndarray, frame_r: np.ndarray) -> None:
        sl = shrink(frame_l, self.scale)
        sr = shrink(frame_r, self.scale)
        # Skip exact camera-buffer repeats (loop faster than cam FPS)
        if self.left and _same_frame_pair(sl, sr, self.left[-1], self.right[-1]):
            return
        self.left.append(sl)
        self.right.append(sr)

    def snapshot(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        return list(self.left), list(self.right)

    def clear(self) -> None:
        self.left.clear()
        self.right.clear()


def _same_frame_pair(
    a_l: np.ndarray,
    a_r: np.ndarray,
    b_l: np.ndarray,
    b_r: np.ndarray,
) -> bool:
    """True only when both sides match the previous pair byte-for-byte."""
    if a_l.shape != b_l.shape or a_r.shape != b_r.shape:
        return False
    return bool(np.array_equal(a_l, b_l) and np.array_equal(a_r, b_r))


@dataclass
class RecordBuffer:
    frames_l: list[np.ndarray] = field(default_factory=list)
    frames_r: list[np.ndarray] = field(default_factory=list)
    dets: list[FrameDet] = field(default_factory=list)
    last_motion_t: float = -1e9
    started: float = 0.0
    # True once significant motion is seen *during* REC (not only the arm frame).
    # Quiet preroll after a false YOLO arm must not end the clip before the ball.
    saw_flight_motion: bool = False

    def clear(self) -> None:
        self.frames_l.clear()
        self.frames_r.clear()
        self.dets.clear()
        self.last_motion_t = -1e9
        self.started = 0.0
        self.saw_flight_motion = False

    def note_flight_motion(self, now: float) -> None:
        self.saw_flight_motion = True
        self.last_motion_t = float(now)

    def both_lost(self, now: float, lost_s: float) -> bool:
        """End REC only after a real in-clip flight has gone quiet."""
        if not self.saw_flight_motion:
            return False
        return (float(now) - float(self.last_motion_t)) > float(lost_s)

    def false_arm_timeout(self, now: float, wait_s: float) -> bool:
        """Armed on a ghost hit, then no flight motion — drop the buffer."""
        if self.saw_flight_motion:
            return False
        return (float(now) - float(self.started)) > float(wait_s)

    def append_pair(
        self,
        frame_l: np.ndarray,
        frame_r: np.ndarray,
        *,
        det_l=None,
        det_r=None,
    ) -> bool:
        """
        Buffer one L/R pair. Returns False if it is an exact repeat of the
        last pair (stale USB/OpenCV buffer) — those are skipped at source.
        """
        if self.frames_l and _same_frame_pair(
            frame_l, frame_r, self.frames_l[-1], self.frames_r[-1],
        ):
            return False
        self.frames_l.append(frame_l)
        self.frames_r.append(frame_r)
        self.dets.append(FrameDet(det_l=det_l, det_r=det_r))
        return True

    def start_from_preroll(
        self,
        pre_l: list[np.ndarray],
        pre_r: list[np.ndarray],
        now: float,
        det_l,
        det_r,
    ) -> None:
        self.clear()
        self.frames_l = list(pre_l)
        self.frames_r = list(pre_r)
        self.dets = [FrameDet() for _ in range(len(self.frames_l))]
        if self.dets:
            self.dets[-1] = FrameDet(det_l=det_l, det_r=det_r)
        self.started = float(now)
        # Do not seed last_motion_t here — arming is not proof the flight started.
        # Flight motion during REC starts the lost-timer.


def scale_det_to_buffer(det, src_wh: tuple[int, int], dst_wh: tuple[int, int]):
    if det is None:
        return None
    sx = dst_wh[0] / max(src_wh[0], 1)
    sy = dst_wh[1] / max(src_wh[1], 1)
    cx, cy, conf, xyxy = det
    xyxy = np.asarray(xyxy, dtype=np.float64).copy()
    xyxy[0] *= sx
    xyxy[2] *= sx
    xyxy[1] *= sy
    xyxy[3] *= sy
    return float(cx) * sx, float(cy) * sy, float(conf), xyxy


def _call_to_event(call: str) -> EventCall | None:
    if call == "goal":
        return EventCall.GOAL
    if call == "wide":
        return EventCall.WIDE
    if call == "post":
        return EventCall.POST
    return None


def _banner_for(call: EventCall, n_stereo: int) -> str:
    if call == EventCall.GOAL:
        return "POINT"
    if call == EventCall.WIDE:
        return "WIDE"
    if call == EventCall.POST:
        return "OFF THE POST"
    if n_stereo == 0:
        # Not a stereo bug by itself — ball never locked in BOTH cams for 3D
        return "NO DEPTH"
    return "STILL IN PLAY"


def _score_call_confidence(
    call: EventCall,
    *,
    crossing: tuple[float, float, float] | None,
    baseline: float,
    n_stereo: int,
    n_frames: int,
    dets: list[FrameDet],
    cross_i_a: int | None,
    cross_i_b: int | None,
    aligned: bool,
) -> tuple[float, str]:
    """
    0–100 confidence for the final Call.

    Geometry (clear of posts) + stereo coverage + YOLO conf near the
    crossing. Post calls stay capped — they are inherently ambiguous.
    """
    if call == EventCall.SHORT:
        return 25.0, "clip too short"
    if n_stereo < MIN_STEREO_FOR_CALL and call == EventCall.NO_CROSS:
        return 20.0, "not enough stereo depth"
    if crossing is None and call == EventCall.NO_CROSS:
        cov = min(1.0, float(n_stereo) / max(4.0, 0.25 * max(n_frames, 1)))
        score = 45.0 + 35.0 * cov
        return round(min(85.0, score), 0), "no plane crossing seen"

    half = max(0.05, float(baseline) * 0.5)
    x = float(crossing[0]) if crossing is not None else 0.0
    # Gap between the ball's edge and the nearest upright (m); larger ⇒ clearer
    ball_r = float(plane.BALL_RADIUS_M)
    if call == EventCall.GOAL:
        margin = max(0.0, half - abs(x) - ball_r)
    elif call == EventCall.WIDE:
        margin = max(0.0, abs(x) - ball_r - half - float(plane.POST_WIDTH_M))
    else:
        margin = abs(abs(x) - half)

    if call == EventCall.GOAL:
        # Deep inside mouth → high; near post band → lower
        geo = float(np.clip(margin / max(0.15, half * 0.35), 0.0, 1.0))
        base = 55.0 + 35.0 * geo
    elif call == EventCall.WIDE:
        geo = float(np.clip(margin / max(0.12, half * 0.3), 0.0, 1.0))
        base = 55.0 + 35.0 * geo
    elif call == EventCall.POST:
        # On-post is a thin band — never claim near-certainty
        base = 50.0 + 15.0 * float(np.clip(1.0 - margin / 0.06, 0.0, 1.0))
    else:
        base = 50.0

    cov = float(np.clip(n_stereo / max(6.0, 0.35 * max(n_frames, 1)), 0.35, 1.0))
    score = base * (0.55 + 0.45 * cov)

    # YOLO confidence around the crossing frames
    idxs = [i for i in (cross_i_a, cross_i_b) if i is not None]
    if not idxs and crossing is not None:
        idxs = list(range(max(0, n_frames - 3), n_frames))
    yolo_vals: list[float] = []
    for i in idxs:
        if i < 0 or i >= len(dets):
            continue
        fd = dets[i]
        for det in (fd.det_l, fd.det_r):
            c = _det_conf(det)
            if c >= 0.07:
                yolo_vals.append(c)
    if yolo_vals:
        yolo = float(sum(yolo_vals) / len(yolo_vals))
        score *= 0.7 + 0.3 * float(np.clip(yolo / 0.55, 0.0, 1.0))
        yolo_note = f"det {yolo:.0%}"
    else:
        yolo_note = "weak dets"
        score *= 0.85

    if aligned:
        score = min(98.0, score + 4.0)
        plane_note = "aligned"
    else:
        score *= 0.92
        plane_note = "not aligned"

    if call == EventCall.POST:
        score = min(score, 72.0)
    score = float(np.clip(round(score), 15.0, 98.0))
    note = f"{plane_note} · margin {margin:.2f}m · {yolo_note}"
    return score, note


def _interpolate_crossing(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    z_plane: float,
    *,
    allow_extrap: bool = False,
    max_t: float = APPROACH_EXTRAP_T_MAX,
) -> tuple[float, float, float] | None:
    """Linear map A→B onto Z=z_plane. Optional short extrapolate past B."""
    za, zb = float(a[2]), float(b[2])
    if abs(za - zb) < 1e-9:
        if abs(zb - z_plane) < 1e-6:
            return (float(b[0]), float(b[1]), float(z_plane))
        return None
    t = (za - z_plane) / (za - zb)
    if allow_extrap:
        if t < 0.0 or t > float(max_t):
            return None
    else:
        if t < 0.0 or t > 1.0:
            return None
    return (
        float(a[0] + t * (b[0] - a[0])),
        float(a[1] + t * (b[1] - a[1])),
        float(z_plane),
    )


def _lerp_xyz(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    t: float,
) -> tuple[float, float, float]:
    t = float(np.clip(t, 0.0, 1.0))
    return (
        float(a[0] + t * (b[0] - a[0])),
        float(a[1] + t * (b[1] - a[1])),
        float(a[2] + t * (b[2] - a[2])),
    )


def _flip_z(
    frame_xyz: list[tuple[float, float, float] | None],
) -> list[tuple[float, float, float] | None]:
    return [
        None if p is None else (float(p[0]), float(p[1]), -float(p[2]))
        for p in frame_xyz
    ]


def _ensure_field_positive_z(
    frame_xyz: list[tuple[float, float, float] | None],
    pace: float = 1.0,
) -> tuple[list[tuple[float, float, float] | None], bool]:
    """
    +Z = field (entering), 0 = plane, −Z = past/through.

    Orient from the first clear crossing: real shot is +→−.
    If the first crossing is −→+ (inverted stereo / wall-first), flip Z.
    Else keep if any +Z sample exists; otherwise flip.
    """
    pts = [p for p in frame_xyz if p is not None]
    if not pts:
        return frame_xyz, False
    for a, b in zip(pts, pts[1:]):
        za, zb = float(a[2]), float(b[2])
        if za > 0.0 and zb <= 0.0:
            return frame_xyz, False
        if za < 0.0 and zb >= 0.0:
            return _flip_z(frame_xyz), True
    if max(float(p[2]) for p in pts) >= 0.0 or _crossed_before_seen(pts, pace) is not None:
        return frame_xyz, False
    return _flip_z(frame_xyz), True


def _crossed_before_seen(
    pts: list[tuple[float, float, float]],
    pace: float = 1.0,
) -> tuple[float, float, float] | None:
    """
    Crossing for a ball already just past the line when both cams first see it:
    run its first step backwards, by one step at most. A step lasts one frame
    at TUNED_FPS, since single frames are too short to measure at high fps.
    """
    if not pts or float(pts[0][2]) > 0.0:
        return None
    a = pts[0]
    # A repeated picture still wobbles by a pixel, so wait for real movement
    reach = max(math.dist(a, p) for p in pts)
    moved = next((k for k, p in enumerate(pts) if math.dist(a, p) > 0.1 * reach), None)
    if moved is None:
        return None
    b = pts[min(moved - 1 + max(1, round(pace)), len(pts) - 1)]
    if float(b[2]) >= float(a[2]):
        return None
    t = float(a[2]) / (float(b[2]) - float(a[2]))
    if t > 1.0:
        return None
    return (a[0] - t * (b[0] - a[0]), a[1] - t * (b[1] - a[1]), 0.0)


def _trim_before_rebound(
    samples: list[tuple[int, tuple[float, float, float]]],
    z_plane: float = 0.0,
) -> list[tuple[int, tuple[float, float, float]]]:
    """Keep path until the first through→field bounce; drop the rebound."""
    if not samples:
        return []
    out = [samples[0]]
    for (_ia, a), (ib, b) in zip(samples, samples[1:]):
        if float(a[2]) < z_plane and float(b[2]) >= z_plane:
            break
        out.append((ib, b))
    return out


def _find_one_way_crossing(
    samples: list[tuple[int, tuple[float, float, float]]],
    frame_xyz: list[tuple[float, float, float] | None],
    z_plane: float = 0.0,
    pace: float = 1.0,
) -> tuple[tuple[float, float, float] | None, str, int | None]:
    """
    First field→through crossing only (+Z → −Z).

    Returns (crossing_xyz, tag, frame_index). Rebound never counts.
    """
    usable = _trim_before_rebound(samples, z_plane)
    if len(usable) < MIN_STEREO_FOR_CALL:
        return None, "", None

    # 1) Adjacent stereo samples
    for (_ia, a), (ib, b) in zip(usable, usable[1:]):
        if float(a[2]) > z_plane and float(b[2]) <= z_plane:
            cross = _interpolate_crossing(a, b, z_plane)
            if cross is not None:
                return cross, f"cross Z {a[2]:+.2f}→{b[2]:+.2f}", int(ib)

    # 2) Sparse hits: gap-fill only inside the pre-rebound span
    i0, i1 = usable[0][0], usable[-1][0]
    window = list(frame_xyz)
    for i in range(len(window)):
        if i < i0 or i > i1:
            window[i] = None
    filled = _fill_frame_xyz_gaps(window, crossing=None, z_plane=z_plane)
    for i in range(i0, i1):
        a, b = filled[i], filled[i + 1]
        if a is None or b is None:
            continue
        if float(a[2]) > z_plane and float(b[2]) <= z_plane:
            cross = _interpolate_crossing(a, b, z_plane)
            if cross is not None:
                return (
                    cross,
                    f"filled-cross Z {a[2]:+.2f}→{b[2]:+.2f}",
                    i + 1,
                )

    # 3) Saw field then through, but missed the exact edge frames
    through = [(i, p) for i, p in usable if p[2] <= z_plane]
    fieldish = [p for _i, p in usable if p[2] > z_plane]
    if through and fieldish:
        i, t0 = through[0]
        return (
            (float(t0[0]), float(t0[1]), float(z_plane)),
            "through Z=0",
            int(i),
        )

    # 4) Already through when first seen by both cams
    if z_plane == 0.0:
        cross = _crossed_before_seen([p for _i, p in usable], pace)
        if cross is not None:
            return cross, "crossed just before both cams saw it", int(usable[0][0])

    # 5) Approaching plane but clip ended before −Z (low fps)
    for j in range(len(usable) - 1, 0, -1):
        _ia, a = usable[j - 1]
        ib, b = usable[j]
        if not (a[2] > b[2] > z_plane):
            continue
        if b[2] > APPROACH_Z_MAX_M:
            continue
        cross = _interpolate_crossing(
            a, b, z_plane, allow_extrap=True, max_t=APPROACH_EXTRAP_T_MAX * pace,
        )
        if cross is not None:
            return (
                cross,
                f"approach Z {a[2]:+.2f}→{b[2]:+.2f} extrap",
                int(ib),
            )

    return None, "", None


def _fill_frame_xyz_gaps(
    frame_xyz: list[tuple[float, float, float] | None],
    *,
    crossing: tuple[float, float, float] | None = None,
    z_plane: float = 0.0,
) -> list[tuple[float, float, float] | None]:
    """
    Linear fill between known stereo frames so replay trail is continuous.
    If a gap straddles Z=0, snap the nearest filled frame to `crossing`.
    """
    out = list(frame_xyz)
    known = [i for i, p in enumerate(out) if p is not None]
    for a, b in zip(known, known[1:]):
        if b <= a + 1:
            continue
        pa, pb = out[a], out[b]
        if pa is None or pb is None:
            continue
        span = b - a
        for k in range(1, span):
            out[a + k] = _lerp_xyz(pa, pb, k / float(span))
        if (
            crossing is not None
            and pa[2] > z_plane
            and pb[2] <= z_plane
            and abs(pa[2] - pb[2]) > 1e-9
        ):
            t = (pa[2] - z_plane) / (pa[2] - pb[2])
            k = int(round(float(np.clip(t, 0.0, 1.0)) * span))
            k = int(np.clip(k, 1, span - 1)) if span > 1 else 0
            idx = a + k if span > 1 else a
            out[idx] = crossing
    return out


def _project_xyz_uv(
    xyz: tuple[float, float, float] | None, P: np.ndarray,
) -> tuple[float, float] | None:
    if xyz is None:
        return None
    try:
        return plane.project_world(P, np.array(xyz, dtype=np.float64))
    except Exception:  # noqa: BLE001
        return None


def _det_conf(det) -> float:
    if det is None:
        return 0.0
    try:
        return float(det[2])
    except (TypeError, ValueError, IndexError):
        return 0.0


def _uv_from_det(det, *, min_conf: float = 0.08) -> tuple[float, float] | None:
    """
    Image-plane ball centre matching the painted yellow box.

    Always use xyxy midpoint (not a drifted cx/cy or coast pred) so the trail
    line stays glued to the box centre.
    """
    if det is None:
        return None
    if _det_conf(det) < float(min_conf):
        return None
    try:
        xyxy = det[3]
        cx = 0.5 * (float(xyxy[0]) + float(xyxy[2]))
        cy = 0.5 * (float(xyxy[1]) + float(xyxy[3]))
        return cx, cy
    except (TypeError, ValueError, IndexError):
        try:
            return float(det[0]), float(det[1])
        except (TypeError, ValueError, IndexError):
            return None


def _reject_uv_outliers(
    uvs: list[tuple[float, float] | None],
    *,
    max_jump_px: float = 160.0,
) -> list[tuple[float, float] | None]:
    """
    Drop a sample that teleports vs both neighbours (phantom / wrong-ID frame).
    Keeps the trail from swinging through a bad centre.
    """
    out = list(uvs)
    n = len(out)
    for i in range(1, n - 1):
        p = out[i]
        if p is None:
            continue
        prev = next((out[j] for j in range(i - 1, -1, -1) if out[j] is not None), None)
        nxt = next((out[j] for j in range(i + 1, n) if out[j] is not None), None)
        if prev is None or nxt is None:
            continue
        # Predicted mid between neighbours
        mid = (0.5 * (prev[0] + nxt[0]), 0.5 * (prev[1] + nxt[1]))
        err = abs(p[0] - mid[0]) + abs(p[1] - mid[1])
        jump_prev = abs(p[0] - prev[0]) + abs(p[1] - prev[1])
        jump_next = abs(p[0] - nxt[0]) + abs(p[1] - nxt[1])
        span = abs(nxt[0] - prev[0]) + abs(nxt[1] - prev[1])
        if err > max_jump_px and jump_prev > max_jump_px and jump_next > max_jump_px:
            out[i] = None
        elif span < max_jump_px * 0.5 and err > max(40.0, 2.5 * span):
            # Neighbours close but this sample is far off the chord
            out[i] = None
    return out


def _is_repeat_frame(fd: FrameDet, prev: FrameDet) -> bool:
    """
    The recorder writes the last picture again when a camera has no new one.
    Counting it as a real sample makes the ball look like it paused mid-air.
    """
    for a, b in ((fd.det_l, prev.det_l), (fd.det_r, prev.det_r)):
        ua, ub = _uv_from_det(a, min_conf=0.0), _uv_from_det(b, min_conf=0.0)
        if ua is None or ub is None or math.dist(ua, ub) > REPEAT_FRAME_PX:
            return False
    return True


def _stereo_trust(fd: FrameDet, P1: np.ndarray, P2: np.ndarray) -> float:
    """0–1: how well the L and R boxes agree on one 3D point."""
    uv_l, uv_r = _uv_from_det(fd.det_l, min_conf=0.0), _uv_from_det(fd.det_r, min_conf=0.0)
    if uv_l is None or uv_r is None:
        return 0.0
    xyz = triangulate_3d(P1, P2, uv_l, uv_r)
    if xyz is None:
        return 0.0
    back = [_project_xyz_uv(tuple(xyz), P) for P in (P1, P2)]
    if None in back:
        return 0.0
    err = 0.5 * (math.dist(back[0], uv_l) + math.dist(back[1], uv_r))
    return 1.0 / (1.0 + (err / REPROJ_SOFT_PX) ** 2)


def _lone_bad_samples(
    dets: list[FrameDet], xyz: list, P1: np.ndarray, P2: np.ndarray, pace: float,
) -> list[int]:
    """
    3D points on their own in time whose left and right boxes don't agree: one
    camera saw the ball, the other something else. There's no neighbour for the
    smoothing to correct them against, and one can fake a crossing.
    """
    known = [i for i, p in enumerate(xyz) if p is not None]
    if len(known) < 4:
        return []
    trust = {i: _stereo_trust(dets[i], P1, P2) for i in known}
    poor = 0.5 * float(np.median(list(trust.values())))
    return [
        i for k, i in enumerate(known)
        if trust[i] < poor
        and (k == 0 or i - known[k - 1] > 1.5 * pace)
        and (k == len(known) - 1 or known[k + 1] - i > 1.5 * pace)
    ]


def _smooth_frame_xyz(
    frame_xyz: list[tuple[float, float, float] | None],
    dets: list[FrameDet],
    P1: np.ndarray,
    P2: np.ndarray,
) -> list[tuple[float, float, float] | None]:
    """Smooth the distinct frames; repeats copy the frame they repeat."""
    keep: list[int] = []
    slot: list[int] = []
    for i, fd in enumerate(dets):
        if i == 0 or not _is_repeat_frame(fd, dets[i - 1]):
            keep.append(i)
        slot.append(len(keep) - 1)
    smooth = _smooth_distinct_xyz(
        [frame_xyz[i] for i in keep],
        [_stereo_trust(dets[i], P1, P2) for i in keep],
    )
    return [smooth[k] for k in slot]


def _smooth_distinct_xyz(
    frame_xyz: list[tuple[float, float, float] | None],
    trust: list[float],
    *,
    max_dev_m: float = 0.10,
) -> list[tuple[float, float, float] | None]:
    """
    Strong path cleanup — no sharp random kinks.

    1) Snap points that sit off the neighbour chord (bad stereo hit), unless
       L/R agree better on them than on a neighbour.
    2) Kill sharp corners (heading change ≫ gentle curve).
    3) 5-tap local line fit so the trail reads as one continuous flight.
    4) After plane through, Z must keep sinking (no bounce-up).
    """
    n = len(frame_xyz)
    if n < 3:
        return list(frame_xyz)

    out: list[tuple[float, float, float] | None] = [
        None if p is None else (float(p[0]), float(p[1]), float(p[2]))
        for p in frame_xyz
    ]

    def _neigh(i: int, arr: list | None = None) -> tuple[
        tuple[float, float, float] | None,
        tuple[float, float, float] | None,
        int | None,
        int | None,
    ]:
        src = arr if arr is not None else out
        prev = prev_i = None
        for j in range(i - 1, -1, -1):
            if src[j] is not None:
                prev, prev_i = src[j], j
                break
        nxt = nxt_i = None
        for j in range(i + 1, n):
            if src[j] is not None:
                nxt, nxt_i = src[j], j
                break
        return prev, nxt, prev_i, nxt_i

    def _dist(a, b) -> float:
        return math.sqrt(
            (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2
        )

    # Pass 1: snap chord outliers (tight)
    for i in range(1, n - 1):
        p = out[i]
        if p is None:
            continue
        prev, nxt, ia, ib = _neigh(i)
        if prev is None or nxt is None or ia is None or ib is None:
            continue
        span_i = float(ib - ia)
        if span_i < 1.0:
            continue
        t = float(i - ia) / span_i
        pred = _lerp_xyz(prev, nxt, t)
        err = _dist(p, pred)
        neigh_dist = _dist(prev, nxt)
        lim = max(float(max_dev_m), 0.35 * neigh_dist)
        if err > lim and trust[i] <= min(trust[ia], trust[ib]):
            out[i] = pred

    # Passes 2–4 average neighbours, so run them on each side of a bounce:
    # smoothing across it drags the turning point back off the goal line.
    known = [i for i, p in enumerate(out) if p is not None]
    if known:
        turn = min(known, key=lambda i: out[i][2])
        if known[0] < turn < known[-1]:
            before = _smooth_flight(out[: turn + 1], trust[: turn + 1])
            return before + _smooth_flight(out[turn:], trust[turn:])[1:]
    return _smooth_flight(out, trust)


def _smooth_flight(
    out: list[tuple[float, float, float] | None],
    trust: list[float],
) -> list[tuple[float, float, float] | None]:
    """Passes 2–4 of `_smooth_frame_xyz` on one bounce-free stretch."""
    # Pass 2: remove sharp turns — replace kink with chord mid
    known = [i for i, p in enumerate(out) if p is not None]
    for k in range(1, len(known) - 1):
        i0, i1, i2 = known[k - 1], known[k], known[k + 1]
        a, b, c = out[i0], out[i1], out[i2]
        if a is None or b is None or c is None:
            continue
        v0 = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        v1 = (c[0] - b[0], c[1] - b[1], c[2] - b[2])
        n0 = math.sqrt(v0[0] ** 2 + v0[1] ** 2 + v0[2] ** 2)
        n1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2 + v1[2] ** 2)
        if n0 < 1e-4 or n1 < 1e-4:
            continue
        dot = (v0[0] * v1[0] + v0[1] * v1[1] + v0[2] * v1[2]) / (n0 * n1)
        # cosθ < 0.25 ≈ turn sharper than ~75° — not a real ball flight
        if dot < 0.25:
            t = float(i1 - i0) / float(max(i2 - i0, 1))
            out[i1] = _lerp_xyz(a, c, t)

    # Pass 3: weighted line fit through up to 2 neighbours each side. A plain
    # average lags a moving ball wherever the window is lopsided (near the ends
    # of the track), which shifts the goal-line crossing.
    known = [i for i, p in enumerate(out) if p is not None]
    sm: list[tuple[float, float, float] | None] = list(out)
    for k, i in enumerate(known):
        idxs = known[max(0, k - 2): k + 3]
        if k == 0 or k == len(known) - 1 or len(idxs) < 3:
            continue
        t = np.array(idxs, dtype=float) - i
        w = np.interp(np.abs(t), [0, 1, 2], [1.0, 0.55, 0.25])
        w *= [max(trust[j], 0.05) for j in idxs]
        A = np.stack([np.ones_like(t), t], axis=1) * w[:, None]
        at = np.linalg.lstsq(A, np.array([out[j] for j in idxs]) * w[:, None], rcond=None)[0][0]
        sm[i] = (float(at[0]), float(at[1]), float(at[2]))
    out = sm

    # Pass 4: once through the plane, Z must keep sinking
    known = [i for i, p in enumerate(out) if p is not None]
    if len(known) >= 3:
        through_i: int | None = None
        for a, b in zip(known, known[1:]):
            za, zb = float(out[a][2]), float(out[b][2])
            if za > 0.0 and zb <= 0.0:
                through_i = b
                break
        if through_i is not None:
            for k in range(1, len(known)):
                i = known[k]
                if i < through_i:
                    continue
                prev = out[known[k - 1]]
                cur = out[i]
                if prev is None or cur is None:
                    continue
                if float(cur[2]) <= float(prev[2]):
                    continue
                if k >= 2 and out[known[k - 2]] is not None:
                    dz = float(prev[2]) - float(out[known[k - 2]][2])
                    new_z = float(prev[2]) + min(0.0, dz)
                else:
                    new_z = float(prev[2])
                out[i] = (float(cur[0]), float(cur[1]), float(new_z))

    return out


def _fill_uv_gaps(
    uvs: list[tuple[float, float] | None],
) -> list[tuple[float, float] | None]:
    """Linear fill between known image UVs so the trail stays continuous."""
    out = list(uvs)
    known = [i for i, p in enumerate(out) if p is not None]
    for a, b in zip(known, known[1:]):
        if b <= a + 1:
            continue
        # Don't bridge huge gaps (wrong association looks like a reverse jump)
        if b - a > 8:
            continue
        ua, ub = out[a], out[b]
        if ua is None or ub is None:
            continue
        # Also skip if the known ends themselves teleport
        if abs(ua[0] - ub[0]) + abs(ua[1] - ub[1]) > 420:
            continue
        span = float(b - a)
        for k in range(1, b - a):
            t = k / span
            out[a + k] = (
                ua[0] + (ub[0] - ua[0]) * t,
                ua[1] + (ub[1] - ua[1]) * t,
            )
    return out


def _smooth_trail_uvs(
    uvs: list[tuple[float, float] | None],
    *,
    pinned: list[bool] | None = None,
) -> list[tuple[float, float] | None]:
    """
    Light 3-tap smooth on filled trail points; keep real det centres pinned.

    Reduces jitter between frames without letting the curve drift off the
    yellow-box centre on frames that actually had a detection.
    """
    n = len(uvs)
    if n < 3:
        return list(uvs)
    pin = pinned if pinned is not None and len(pinned) == n else [False] * n
    out: list[tuple[float, float] | None] = [None] * n
    for i in range(n):
        p = uvs[i]
        if p is None:
            continue
        if pin[i]:
            out[i] = (float(p[0]), float(p[1]))
            continue
        prev = uvs[i - 1] if i > 0 else None
        nxt = uvs[i + 1] if i + 1 < n else None
        if prev is None or nxt is None:
            out[i] = (float(p[0]), float(p[1]))
            continue
        # Skip smooth across a break
        if abs(prev[0] - p[0]) + abs(prev[1] - p[1]) > 280:
            out[i] = (float(p[0]), float(p[1]))
            continue
        if abs(nxt[0] - p[0]) + abs(nxt[1] - p[1]) > 280:
            out[i] = (float(p[0]), float(p[1]))
            continue
        out[i] = (
            0.25 * prev[0] + 0.50 * p[0] + 0.25 * nxt[0],
            0.25 * prev[1] + 0.50 * p[1] + 0.25 * nxt[1],
        )
    return out


def _build_trail_uvs(
    dets: list[FrameDet],
    *,
    side: str,
    frame_xyz: list[tuple[float, float, float] | None] | None = None,
    P: np.ndarray | None = None,
    raw_frame_xyz: list[tuple[float, float, float] | None] | None = None,
) -> list[tuple[float, float] | None]:
    """
    Replay trail UVs locked to painted ball centres (xyxy midpoint).

    Never reproject plane-shifted XYZ (P expects raw camera-world). Optional
    raw_frame_xyz / P only fills frames with no solid det on that side.
    """
    raw_uvs: list[tuple[float, float] | None] = []
    pinned: list[bool] = []
    for i, fd in enumerate(dets):
        det = fd.det_l if side == "l" else fd.det_r
        # min_conf=0 — any painted yellow box must anchor the trail (wall
        # bounce / low-conf frames still show a box).
        uv = _uv_from_det(det, min_conf=0.0)
        from_det = uv is not None
        if uv is None and P is not None:
            raw = None
            if raw_frame_xyz is not None and i < len(raw_frame_xyz):
                raw = raw_frame_xyz[i]
            elif frame_xyz is not None and i < len(frame_xyz):
                # legacy: only safe if coords are already in camera-world
                raw = frame_xyz[i]
            if raw is not None:
                uv = _project_xyz_uv(raw, P)
        raw_uvs.append(uv)
        pinned.append(from_det)

    cleaned = _reject_uv_outliers(raw_uvs)
    # Always keep real det centres. Outlier reject treats wall bounces as
    # teleports and used to clear the pin — then the trail missed the box.
    for i in range(len(cleaned)):
        if pinned[i] and raw_uvs[i] is not None:
            cleaned[i] = (float(raw_uvs[i][0]), float(raw_uvs[i][1]))
    filled = _fill_uv_gaps(cleaned)
    return _smooth_trail_uvs(filled, pinned=pinned)


def _crossing_uv_from_dets(
    dets: list[FrameDet],
    *,
    side: str,
    i_a: int,
    i_b: int,
    z_a: float,
    z_b: float,
    z_plane: float,
) -> tuple[float, float] | None:
    """Lerp image ball centres across the Z-plane crossing frames."""
    if i_a < 0 or i_b < 0 or i_a >= len(dets) or i_b >= len(dets):
        return None
    det_a = dets[i_a].det_l if side == "l" else dets[i_a].det_r
    det_b = dets[i_b].det_l if side == "l" else dets[i_b].det_r
    # Any box counts, as in _both_cams_solid — motion-tracked ones carry ~0.03
    ua = _uv_from_det(det_a, min_conf=0.0)
    ub = _uv_from_det(det_b, min_conf=0.0)
    if ua is None and ub is None:
        return None
    if ua is None:
        return ub
    if ub is None:
        return ua
    denom = float(z_a) - float(z_b)
    if abs(denom) < 1e-9:
        return ub
    t = (float(z_a) - float(z_plane)) / denom
    t = float(np.clip(t, 0.0, 1.0))
    return (ua[0] + (ub[0] - ua[0]) * t, ua[1] + (ub[1] - ua[1]) * t)


def _has_ball_box(det) -> bool:
    """True if this cam has a painted yellow ball box (any conf)."""
    if det is None:
        return False
    try:
        xyxy = det[3]
        return abs(float(xyxy[2]) - float(xyxy[0])) >= 1.0
    except (TypeError, ValueError, IndexError):
        return _det_conf(det) > 0.0


def _both_cams_solid(fd: FrameDet, *, solid: float = 0.0) -> bool:
    """True when both cameras have a ball box this frame (box = enough)."""
    _ = solid  # kept for call-site compat; boxes beat conf for dual-cam lock
    return _has_ball_box(fd.det_l) and _has_ball_box(fd.det_r)


def _nearest_both_cam_frame(
    dets: list[FrameDet],
    i: int,
    *,
    radius: int = 6,
) -> int | None:
    """Nearest frame index where both cams have a ball box."""
    n = len(dets)
    if n < 1:
        return None
    for d in range(0, int(radius) + 1):
        for j in (int(i) - d, int(i) + d):
            if 0 <= j < n and _both_cams_solid(dets[j]):
                return j
    return None


def _stereo_xyz_same_frame(
    fd: FrameDet,
    P1: np.ndarray,
    P2: np.ndarray,
    pos_l: np.ndarray,
    pos_r: np.ndarray,
) -> np.ndarray | None:
    """Both cams have a ball box → triangulate (xyxy centres). Always try."""
    if not _both_cams_solid(fd):
        return None
    # Soft reproj: 40px was dropping real dual-box frames (no XYZ on screen)
    xyz = plane.estimate_ball_xyz(
        fd.det_l, fd.det_r, P1, P2, pos_l, pos_r,
        face_correct=False, reproj_max_px=90.0,
    )
    if xyz is not None:
        return xyz
    # Last resort for HUD: raw triangulate, no reproj gate
    return plane.estimate_ball_xyz(
        fd.det_l, fd.det_r, P1, P2, pos_l, pos_r,
        face_correct=False, reproj_max_px=0.0,
    )


def _shift_z(
    frame_xyz: list[tuple[float, float, float] | None],
    z_shift: float,
) -> list[tuple[float, float, float] | None]:
    """Map raw camera-world Z → plane-relative (green mouth at 0)."""
    return [
        None if p is None else (float(p[0]), float(p[1]), float(p[2]) - z_shift)
        for p in frame_xyz
    ]


def _unshift_crossing(
    crossing: tuple[float, float, float] | None,
    z_shift: float,
) -> tuple[float, float, float] | None:
    """Plane-relative crossing → raw camera-world for projection with P."""
    if crossing is None:
        return None
    return (float(crossing[0]), float(crossing[1]), float(crossing[2]) + z_shift)


def _bar_uv_from_clicks(
    far: list,
    near: list,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Far[0] + near[0] = mouth/bar marks (BOT of each upright)."""
    if len(far) < 1 or len(near) < 1:
        return None
    try:
        a = (float(far[0][0]), float(far[0][1]))
        b = (float(near[0][0]), float(near[0][1]))
    except (TypeError, ValueError, IndexError):
        return None
    if math.hypot(b[0] - a[0], b[1] - a[1]) < 4.0:
        return None
    return a, b


def _mouth_pins_from_clicks(
    far: list,
    near: list,
) -> tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
] | None:
    """Far/near BOT+TOP clicks → mouth pins for one camera (image space)."""
    if len(far) < 2 or len(near) < 2:
        return None
    try:
        far_bot = (float(far[0][0]), float(far[0][1]))
        far_top = (float(far[1][0]), float(far[1][1]))
        near_bot = (float(near[0][0]), float(near[0][1]))
        near_top = (float(near[1][0]), float(near[1][1]))
    except (TypeError, ValueError, IndexError):
        return None
    if math.hypot(far_top[0] - far_bot[0], far_top[1] - far_bot[1]) < 2.0:
        return None
    if math.hypot(near_top[0] - near_bot[0], near_top[1] - near_bot[1]) < 2.0:
        return None
    if math.hypot(near_bot[0] - far_bot[0], near_bot[1] - far_bot[1]) < 4.0:
        return None
    return far_bot, far_top, near_bot, near_top


def bar_uvs_from_align_clicks(
    clicks: "plane.ClickState | None",
) -> tuple[
    tuple[tuple[float, float], tuple[float, float]] | None,
    tuple[tuple[float, float], tuple[float, float]] | None,
]:
    """Extract L/R mouth-bar endpoints from Align far/near BOT clicks."""
    if clicks is None:
        return None, None
    return (
        _bar_uv_from_clicks(list(clicks.far_l), list(clicks.near_l)),
        _bar_uv_from_clicks(list(clicks.far_r), list(clicks.near_r)),
    )


def mouth_pins_from_align_clicks(
    clicks: "plane.ClickState | None",
) -> tuple[
    tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ] | None,
    tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ] | None,
]:
    """L/R mouth pins (far_bot, far_top, near_bot, near_top) from Align."""
    if clicks is None:
        return None, None
    return (
        _mouth_pins_from_clicks(list(clicks.far_l), list(clicks.near_l)),
        _mouth_pins_from_clicks(list(clicks.far_r), list(clicks.near_r)),
    )


def _line_side(
    a: tuple[float, float],
    b: tuple[float, float],
    p: tuple[float, float],
) -> float:
    """Signed 2D cross product; sign = which side of directed line AB."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _point_in_poly(
    p: tuple[float, float],
    poly: list[tuple[float, float]],
) -> bool:
    """Ray-cast point-in-polygon (image UV)."""
    if len(poly) < 3:
        return False
    x, y = float(p[0]), float(p[1])
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside


def _uv_between_posts(
    uv: tuple[float, float],
    far_bot: tuple[float, float],
    far_top: tuple[float, float],
    near_bot: tuple[float, float],
    near_top: tuple[float, float],
) -> bool:
    """True if UV sits between the two yellow uprights in image space."""
    s_far = _line_side(far_bot, far_top, uv)
    s_near = _line_side(near_bot, near_top, uv)
    # Between = opposite signs (or on a post line)
    return s_far * s_near <= 0.0


def _mouth_through_quad(
    far_bot: tuple[float, float],
    far_top: tuple[float, float],
    near_bot: tuple[float, float],
    near_top: tuple[float, float],
    *,
    past_bar: float = 0.85,
) -> list[tuple[float, float]]:
    """
    2D region past the yellow bar (toward camera / under-bar rungs).

    Not the field-side mouth opening (that would fire while the ball is still
    approaching). Only the strip the ball enters after crossing the yellow line.
    """
    def _past(bot: tuple[float, float], top: tuple[float, float]) -> tuple[float, float]:
        return (
            bot[0] + past_bar * (bot[0] - top[0]),
            bot[1] + past_bar * (bot[1] - top[1]),
        )

    return [far_bot, near_bot, _past(near_bot, near_top), _past(far_bot, far_top)]


def _find_uv_bar_crossing(
    trail: list[tuple[float, float] | None],
    bar_a: tuple[float, float],
    bar_b: tuple[float, float],
) -> tuple[int, tuple[float, float]] | None:
    """First time the trail flips sides of the mouth line on screen."""
    prev_uv: tuple[float, float] | None = None
    prev_side: float | None = None
    gap = 0
    eps = 1e-3
    for i, uv in enumerate(trail):
        if uv is None:
            gap += 1
            if gap > 3:
                prev_uv = None
                prev_side = None
            continue
        gap = 0
        side = _line_side(bar_a, bar_b, uv)
        if abs(side) < eps:
            signed = prev_side if prev_side is not None else 0.0
            if signed == 0.0:
                prev_uv = uv
                continue
        else:
            signed = 1.0 if side > 0.0 else -1.0
        if prev_uv is not None and prev_side is not None and signed != prev_side:
            s0 = _line_side(bar_a, bar_b, prev_uv)
            s1 = _line_side(bar_a, bar_b, uv)
            if abs(s0 - s1) < 1e-9:
                cuv = uv
            else:
                t = float(np.clip(s0 / (s0 - s1), 0.0, 1.0))
                cuv = (
                    prev_uv[0] + t * (uv[0] - prev_uv[0]),
                    prev_uv[1] + t * (uv[1] - prev_uv[1]),
                )
            return int(i), cuv
        prev_uv = uv
        prev_side = signed
    return None


def _x_from_bar_lerp(
    cross_uv: tuple[float, float],
    bar_far: tuple[float, float],
    bar_near: tuple[float, float],
    x_far: float,
    x_near: float,
) -> float:
    """Where the cross sits along the bar → mouth X (outside = wide)."""
    dx = bar_near[0] - bar_far[0]
    dy = bar_near[1] - bar_far[1]
    denom = dx * dx + dy * dy
    if denom < 1e-6:
        return 0.5 * (float(x_far) + float(x_near))
    t = (
        (cross_uv[0] - bar_far[0]) * dx
        + (cross_uv[1] - bar_far[1]) * dy
    ) / denom
    return float(x_far + t * (x_near - x_far))


def _try_2d_bar_cross_call(
    *,
    dets: list[FrameDet],
    world_xyz: list[tuple[float, float, float] | None],
    P1: np.ndarray,
    P2: np.ndarray,
    call_baseline: float,
    bar_l: tuple[tuple[float, float], tuple[float, float]] | None,
    bar_r: tuple[tuple[float, float], tuple[float, float]] | None,
    mouth_l: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ] | None = None,
    mouth_r: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ] | None = None,
) -> tuple[
    EventCall,
    tuple[float, float, float] | None,
    tuple[float, float] | None,
    tuple[float, float] | None,
    int,
    str,
] | None:
    """
    2D mouth Call (either camera) — never leave SIP if the ball centre is
    inside the yellow plane / between the posts on screen.

    Priority:
      1) Ball UV inside mouth plane polygon (or between posts in that sheet)
         → POINT / WIDE / POST from bar-X at that UV
      2) Ball trail flips across the yellow bar line → same X Call

    One cam is enough. XYZ/stereo still need both cams elsewhere.
    """
    half = 0.5 * float(call_baseline)
    # label, bar(far,near), P, x_far, x_near, optional mouth pins
    specs: list[tuple[
        str,
        tuple[tuple[float, float], tuple[float, float]] | None,
        np.ndarray,
        float,
        float,
        tuple[
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
        ] | None,
    ]] = []
    if bar_l is not None or mouth_l is not None:
        bar = bar_l
        if bar is None and mouth_l is not None:
            bar = (mouth_l[0], mouth_l[2])  # far_bot, near_bot
        specs.append(("L", bar, P1, +half, -half, mouth_l))
    if bar_r is not None or mouth_r is not None:
        bar = bar_r
        if bar is None and mouth_r is not None:
            bar = (mouth_r[0], mouth_r[2])
        specs.append(("R", bar, P2, -half, +half, mouth_r))
    if not specs:
        return None

    # best = (frame_i, label, cuv, x_est, kind)
    best: tuple[int, str, tuple[float, float], float, str] | None = None

    for label, bar, P, x_far, x_near, pins in specs:
        trail = _build_trail_uvs(
            dets, side="l" if label == "L" else "r",
            raw_frame_xyz=world_xyz, P=P,
        )
        through_poly: list[tuple[float, float]] | None = None
        if pins is not None:
            far_bot, far_top, near_bot, near_top = pins
            through_poly = _mouth_through_quad(
                far_bot, far_top, near_bot, near_top,
            )

        # 1) Ball centre past the yellow line between the posts / in through strip
        # Prefer raw yellow-box centres (trail smoothing can skip the cross).
        if through_poly is not None and pins is not None:
            far_bot, far_top, near_bot, near_top = pins
            past_ref = (
                far_bot[0] + (far_bot[0] - far_top[0]),
                far_bot[1] + (far_bot[1] - far_top[1]),
            )
            bar_ends = bar if bar is not None else (far_bot, near_bot)
            side_key = "l" if label == "L" else "r"
            for i, fd in enumerate(dets):
                det = fd.det_l if side_key == "l" else fd.det_r
                uv = _uv_from_det(det, min_conf=0.0)
                if uv is None and i < len(trail):
                    uv = trail[i]
                if uv is None:
                    continue
                between = _uv_between_posts(
                    uv, far_bot, far_top, near_bot, near_top,
                )
                on_through = (
                    _line_side(bar_ends[0], bar_ends[1], uv)
                    * _line_side(bar_ends[0], bar_ends[1], past_ref)
                ) >= 0.0
                in_strip = _point_in_poly(uv, through_poly)
                if not ((between and on_through) or in_strip):
                    continue
                x_est = _x_from_bar_lerp(
                    uv, bar_ends[0], bar_ends[1], x_far, x_near,
                )
                kind = (
                    "between-posts"
                    if (between and on_through)
                    else "through-strip"
                )
                if best is None or i < best[0]:
                    best = (i, label, uv, float(x_est), kind)
                break

        # 2) Yellow bar side-flip (POINT / WIDE / POST from X)
        if bar is not None:
            hit = _find_uv_bar_crossing(trail, bar[0], bar[1])
            if hit is not None:
                fi, cuv = hit
                x_est = _x_from_bar_lerp(cuv, bar[0], bar[1], x_far, x_near)
                if best is None or fi < best[0]:
                    best = (fi, label, cuv, float(x_est), "bar-cross")

    if best is None:
        return None

    fi, label, cuv, x_est, kind = best
    crossing = (float(x_est), 0.0, 0.0)
    ball_r = float(getattr(plane, "BALL_RADIUS_M", 0.11) or 0.11)
    raw = plane.live_ball_call(crossing[0], 0.0, call_baseline, ball_r)
    ev = _call_to_event(raw)
    if ev is None:
        return None
    half = 0.5 * float(call_baseline)
    need = half - ball_r
    return (
        ev,
        crossing,
        cuv if label == "L" else None,
        cuv if label == "R" else None,
        int(fi),
        f"2D {kind} {label} X={x_est:+.3f} full-ball need |X|≤{need:.3f} {raw}",
    )


def _whole_ball_over(
    crossing: tuple[float, float, float],
    frame_xyz: list[tuple[float, float, float] | None],
    start_i: int,
    ball_r: float,
) -> tuple[tuple[float, float, float], int] | None:
    """
    Where and in which frame the whole ball is first past the line, not just its
    centre. None if it wasn't tracked that far (or came back first).
    """
    prev = crossing
    for i in range(start_i, len(frame_xyz)):
        p = frame_xyz[i]
        if p is None:
            continue
        if p[2] > 0.0:
            return None
        if p[2] <= -ball_r:
            t = (prev[2] + ball_r) / (prev[2] - p[2])
            return _lerp_xyz(prev, p, t), i
        prev = p
    return None


def decide_from_dets(
    dets: list[FrameDet],
    P1: np.ndarray,
    P2: np.ndarray,
    pos_l: np.ndarray,
    pos_r: np.ndarray,
    baseline: float,
    *,
    z_plane: float = 0.0,
    bar_l: tuple[tuple[float, float], tuple[float, float]] | None = None,
    bar_r: tuple[tuple[float, float], tuple[float, float]] | None = None,
    align_clicks: "plane.ClickState | None" = None,
    fps: float | None = None,
    wh: tuple[int, int] | None = None,
) -> EventResult:
    """
    Decisive Call ⟺ green mark on both cams at the plane cross.

    Stereo Z=0 preferred; 2D yellow-line only if both cams see the ball and
    we can paint the mark on L and R. XYZ only on both-cam frames.

    wh (picture size) lets the whole flight be fitted at once (flight_fit.py),
    which then makes the call.
    """
    mouth_l = mouth_r = None
    if align_clicks is not None:
        if bar_l is None and bar_r is None:
            bar_l, bar_r = bar_uvs_from_align_clicks(align_clicks)
        mouth_l, mouth_r = mouth_pins_from_align_clicks(align_clicks)
    pace = _pace(fps)
    z_shift = float(z_plane)
    call_baseline = float(baseline) if float(baseline) > 0.05 else 1.0

    world_xyz: list[tuple[float, float, float] | None] = []
    plane_xyz: list[tuple[float, float, float] | None] = []
    for fd in dets:
        xyz = _stereo_xyz_same_frame(fd, P1, P2, pos_l, pos_r)
        if xyz is None:
            world_xyz.append(None)
            plane_xyz.append(None)
            continue
        world_xyz.append((float(xyz[0]), float(xyz[1]), float(xyz[2])))
        plane_xyz.append(world_xyz[-1])

    for i in _lone_bad_samples(dets, plane_xyz, P1, P2, pace):
        world_xyz[i] = plane_xyz[i] = None

    frame_xyz = _shift_z(plane_xyz, z_shift)
    # Marked posts on a full-size goal settle which side is the field, so there a
    # ball coming back out from behind is just that. Test rigs may be mirrored.
    z_flipped = False
    if not (call_baseline > 3.0 and align_clicks is not None and align_clicks.both_posts_ready()):
        frame_xyz, z_flipped = _ensure_field_positive_z(frame_xyz, pace)
    if z_flipped:
        world_xyz = [
            None if p is None else (float(p[0]), float(p[1]), float(p[2]) + z_shift)
            for p in frame_xyz
        ]

    # Outlier snap + smooth so a bad stereo hit doesn't kink the curve / raise Z
    frame_xyz = _smooth_frame_xyz(frame_xyz, dets, P1, P2)

    samples = [(i, p) for i, p in enumerate(frame_xyz) if p is not None]
    n_same = len(samples)
    note = f"{DECIDE_CODE}; both-cam stereo={n_same}/{len(dets)}"
    if z_flipped:
        note += "; Z flipped so + is field"

    crossing: tuple[float, float, float] | None = None
    cross_i_a: int | None = None
    cross_i_b: int | None = None
    cross_z_a = 0.0
    cross_z_b = 0.0
    final = EventCall.NO_CROSS
    from_2d_bar = measured = False
    call_x_2d: float | None = None
    plane_z = 0.0
    if n_same >= MIN_STEREO_FOR_CALL:
        crossing, tag, fi = _find_one_way_crossing(samples, frame_xyz, plane_z, pace)
        measured = tag.startswith("cross Z")  # the ball was seen on both sides of the line
        if crossing is not None and fi is not None:
            cross_i_b = int(fi)
            prev = [
                (i, p) for i, p in samples
                if i < cross_i_b and float(p[2]) > plane_z
            ]
            if prev:
                cross_i_a, pa = prev[-1]
                cross_z_a = float(pa[2])
            pb = frame_xyz[cross_i_b] if 0 <= cross_i_b < len(frame_xyz) else None
            if pb is not None:
                cross_z_b = float(pb[2])
            if cross_i_a is None:
                cross_i_a = max(0, cross_i_b - 1)
                if not _both_cams_solid(dets[cross_i_a]):
                    cross_i_a = cross_i_b
                pa2 = frame_xyz[cross_i_a]
                if pa2 is not None:
                    cross_z_a = float(pa2[2])
            if not (
                0 <= cross_i_a < len(dets)
                and 0 <= cross_i_b < len(dets)
                and _both_cams_solid(dets[cross_i_a])
                and _both_cams_solid(dets[cross_i_b])
            ):
                note += "; Z=0 skipped (not both cams)"
                crossing = None
                cross_i_a = cross_i_b = None
            else:
                ball_r = float(getattr(plane, "BALL_RADIUS_M", 0.11) or 0.11)
                raw = plane.live_ball_call(
                    crossing[0], plane_z, call_baseline, ball_r,
                )
                ev = _call_to_event(raw)
                if ev is not None:
                    final = ev
                    half = float(call_baseline) * 0.5
                    need = half - ball_r
                    note += (
                        f"; {tag} X={crossing[0]:+.3f} "
                        f"full-ball need |X|≤{need:.3f}m (r={ball_r:.2f}) {raw}"
                    )
                else:
                    crossing = None
                    cross_i_a = cross_i_b = None
        else:
            crossing = None
    elif n_same == 0:
        note += "; no both-cam stereo"
    else:
        note += "; need ≥2 both-cam stereo pts for Z=0"

    # 2D yellow mouth: ball passed the line on screen → must be point/wide/post
    # even if stereo Z never hit 0. Need a nearby both-cam frame for the mark.
    if final == EventCall.NO_CROSS and (
        bar_l is not None or bar_r is not None
        or mouth_l is not None or mouth_r is not None
    ):
        hit2d = _try_2d_bar_cross_call(
            dets=dets,
            world_xyz=world_xyz,
            P1=P1,
            P2=P2,
            call_baseline=call_baseline,
            bar_l=bar_l,
            bar_r=bar_r,
            mouth_l=mouth_l,
            mouth_r=mouth_r,
        )
        if hit2d is not None:
            ev2d, cross2d, _uv_hint_l, _uv_hint_r, fi2d, note2d = hit2d
            mark_i = _nearest_both_cam_frame(dets, int(fi2d), radius=round(8 * pace))
            if mark_i is not None:
                at = frame_xyz[mark_i]
                max_z = BAR_CROSS_MAX_Z_FRAC * call_baseline
                if at is not None and float(at[2]) > max_z:
                    note += (
                        f"; 2D cross overruled, 3D still {at[2]:.2f}m in front "
                        f"({note2d})"
                    )
                else:
                    if at is not None:
                        # The image says *when* it crossed. Its X ignores ball
                        # height, so take *where* from the 3D track.
                        cross2d = (float(at[0]), float(at[1]), 0.0)
                        ball_r = float(getattr(plane, "BALL_RADIUS_M", 0.11) or 0.11)
                        ev2d = _call_to_event(plane.live_ball_call(
                            cross2d[0], 0.0, call_baseline, ball_r,
                        )) or ev2d
                        note2d += f" → 3D X={cross2d[0]:+.3f}"
                    final = ev2d
                    from_2d_bar = True
                    call_x_2d = float(cross2d[0]) if cross2d is not None else None
                    crossing = cross2d
                    cross_i_b = int(mark_i)
                    cross_i_a = max(0, cross_i_b - 1)
                    note += f"; {note2d} mark@{mark_i}"
            else:
                note += (
                    f"; 2D crossed yellow line but no both-cam frame for mark "
                    f"({note2d})"
                )
        else:
            which = []
            if mouth_l is not None or bar_l is not None:
                which.append("L")
            if mouth_r is not None or bar_r is not None:
                which.append("R")
            note += f"; 2D mouth checked ({'+'.join(which)}) no inside/cross"
    elif final == EventCall.NO_CROSS:
        note += "; 2D mouth skipped (no Align post clicks)"

    frame_uv_l = _build_trail_uvs(
        dets, side="l", raw_frame_xyz=world_xyz, P=P1,
    )
    frame_uv_r = _build_trail_uvs(
        dets, side="r", raw_frame_xyz=world_xyz, P=P2,
    )

    # Green mark: both cams must have a box on the mark frame. For 2D Call only
    # that frame matters (not the previous one) — voiding on prev one-cam was
    # wrongly turning yellow-line crosses into SIP.
    crossing_uv_l = crossing_uv_r = None
    crossing_frame_i: int | None = None
    mark_frame_i: int | None = None
    if final != EventCall.NO_CROSS and cross_i_b is not None:
        mark_i = int(cross_i_b)
        if from_2d_bar:
            if not (0 <= mark_i < len(dets) and _both_cams_solid(dets[mark_i])):
                alt = _nearest_both_cam_frame(dets, mark_i, radius=round(8 * pace))
                mark_i = int(alt) if alt is not None else mark_i
            if 0 <= mark_i < len(dets) and _both_cams_solid(dets[mark_i]):
                uv_l = _uv_from_det(dets[mark_i].det_l, min_conf=0.0)
                uv_r = _uv_from_det(dets[mark_i].det_r, min_conf=0.0)
            else:
                uv_l = uv_r = None
        elif (
            cross_i_a is not None
            and 0 <= cross_i_a < len(dets)
            and 0 <= mark_i < len(dets)
            and _both_cams_solid(dets[cross_i_a])
            and _both_cams_solid(dets[mark_i])
        ):
            uv_l = _crossing_uv_from_dets(
                dets, side="l",
                i_a=cross_i_a, i_b=mark_i,
                z_a=cross_z_a, z_b=cross_z_b, z_plane=plane_z,
            )
            uv_r = _crossing_uv_from_dets(
                dets, side="r",
                i_a=cross_i_a, i_b=mark_i,
                z_a=cross_z_a, z_b=cross_z_b, z_plane=plane_z,
            )
            # Between two pictures the ball doesn't move evenly on screen, so a
            # straight line between its boxes lands short: use the 3D point
            at = (crossing[0], crossing[1], crossing[2])
            # A ball centred on the line always looks like it's on the far post
            # from beside the goal, so mark it once it is all the way over
            over = None if final == EventCall.POST else _whole_ball_over(
                at, frame_xyz, mark_i, float(getattr(plane, "BALL_RADIUS_M", 0.11) or 0.11),
            )
            if over is not None:
                at, mark_frame_i = over
            at = (at[0], at[1], at[2] + z_shift)
            uv_l = _project_xyz_uv(at, P1) or uv_l
            uv_r = _project_xyz_uv(at, P2) or uv_r
        else:
            uv_l = uv_r = None

        if uv_l is not None and uv_r is not None:
            crossing_uv_l = uv_l
            crossing_uv_r = uv_r
            crossing_frame_i = int(mark_i)
            if mark_frame_i is None:
                mark_frame_i = crossing_frame_i
            cross_i_b = int(mark_i)
        else:
            note += "; Call voided (no green mark on both cams)"
            final = EventCall.NO_CROSS
            crossing = None
            from_2d_bar = False
            call_x_2d = None
    elif final != EventCall.NO_CROSS:
        note += "; Call voided (no mark frame)"
        final = EventCall.NO_CROSS
        crossing = None
        from_2d_bar = False
        call_x_2d = None

    # One flight through everything both cameras saw. It has the last word: the
    # steps above only stand when the sightings don't add up to a ball in flight.
    verdict = None
    if wh is not None and not z_shift and not z_flipped:
        verdict = judge(
            [fd.det_l for fd in dets], [fd.det_r for fd in dets], P1, P2,
            Goal(0.5 * call_baseline, float(plane.POST_WIDTH_M), float(plane.BALL_RADIUS_M)),
            fps=float(fps or TUNED_FPS), wh=wh, **({"mark_px": align_clicks.doubt_px()} if align_clicks is not None else {}),
        )
    if verdict is not None:
        final = _call_to_event(verdict.call) or EventCall.NO_CROSS
        crossing = crossing_uv_l = crossing_uv_r = call_x_2d = None
        crossing_frame_i = mark_frame_i = None
        from_2d_bar = False
        for i, p in verdict.path.items():
            frame_xyz[i] = world_xyz[i] = p
        if verdict.cross is not None and final != EventCall.NO_CROSS:
            crossing = (*verdict.cross, 0.0)
            crossing_frame_i = mark_frame_i = int(np.clip(math.ceil(verdict.frame), 0, len(dets) - 1))
            over = None if final == EventCall.POST else _whole_ball_over(
                crossing, frame_xyz, crossing_frame_i, float(plane.BALL_RADIUS_M),
            )
            at = crossing
            if over is not None:
                at, mark_frame_i = over
            crossing_uv_l, crossing_uv_r = _project_xyz_uv(at, P1), _project_xyz_uv(at, P2)
        note += f"; flight: {verdict.note()}"

    unsure = verdict is not None and not verdict.call
    if verdict is None and wh is not None and call_baseline > 3.0 and final != EventCall.NO_CROSS and not measured:
        # On a full-size goal a guess from one picture has been a point given for a
        # ball that came back off the post. Better to say so.
        unsure = True
        final = EventCall.NO_CROSS
        crossing = crossing_uv_l = crossing_uv_r = call_x_2d = None
        crossing_frame_i = mark_frame_i = None
        from_2d_bar = False
        note += "; not measured through the line, so no call"

    path = [p for p in frame_xyz if p is not None]
    if (
        crossing is not None
        and crossing_uv_l is not None
        and not any(abs(p[2] - plane_z) < 1e-4 for p in path)
    ):
        path.append(crossing)

    conf_crossing = crossing
    if conf_crossing is None and call_x_2d is not None:
        conf_crossing = (float(call_x_2d), 0.0, 0.0)
    conf, conf_note = _score_call_confidence(
        final,
        crossing=conf_crossing,
        baseline=call_baseline,
        n_stereo=n_same,
        n_frames=len(dets),
        dets=dets,
        cross_i_a=cross_i_a,
        cross_i_b=cross_i_b,
        aligned=align_clicks is not None and align_clicks.both_posts_ready(),
    )
    if unsure and verdict is None:
        conf, conf_note = 0.0, "not seen well enough to call"
    if verdict is not None:
        conf, conf_note = verdict.confidence(), verdict.reason()
    note = f"{note}; conf {conf:.0f}% ({conf_note})"

    return EventResult(
        call=final,
        # Not seen well enough isn't the same as seen to stay out
        banner="NO CALL" if unsure else _banner_for(final, n_same),
        path_xyz=path,
        frame_xyz=frame_xyz,
        frame_xyz_world=list(world_xyz),
        frame_uv_l=frame_uv_l,
        frame_uv_r=frame_uv_r,
        crossing_xyz=crossing if crossing_uv_l is not None else None,
        crossing_uv_l=crossing_uv_l,
        crossing_uv_r=crossing_uv_r,
        crossing_frame_i=crossing_frame_i,
        mark_frame_i=mark_frame_i,
        n_frames=len(dets),
        n_stereo=n_same,
        call_baseline_m=float(call_baseline),
        cam_projs=(P1, P2),
        from_2d_bar=bool(from_2d_bar),
        call_x_m=(
            float(call_x_2d) if call_x_2d is not None
            else (float(crossing[0]) if crossing is not None else None)
        ),
        dets=list(dets),
        message=note,
        confidence=conf,
        confidence_note=conf_note,
        speed_ms=verdict.speed if verdict is not None and crossing is not None else None,
        cross_doubt_m=verdict.sigma if verdict is not None and crossing is not None else None,
        hit_post=verdict is not None and verdict.hit_post,
    )


def _write_mp4(path: Path, frames: list[np.ndarray], fps: float) -> None:
    if not frames:
        raise RuntimeError("no frames")
    h, w = frames[0].shape[:2]
    write_fps = float(max(8.0, float(fps) or 15.0))
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), write_fps, (w, h),
    )
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter failed for {path}")
    try:
        for fr in frames:
            if fr.shape[0] != h or fr.shape[1] != w:
                fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
            writer.write(fr)
    finally:
        writer.release()


def save_event(
    result: EventResult,
    fps: float,
) -> str | None:
    """Save side-by-side MP4 + JSON call under exports/stereo/events/."""
    if not result.frames_l or not result.frames_r:
        return None
    EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = EVENTS_DIR / f"event_{stamp}_{result.call.value}"
    n = 1
    while stem.with_suffix(".json").exists():  # two shots in the same second
        stem = EVENTS_DIR / f"event_{stamp}_{n}_{result.call.value}"
        n += 1
    mp4 = stem.with_suffix(".mp4")
    meta = stem.with_suffix(".json")

    h = max(result.frames_l[0].shape[0], result.frames_r[0].shape[0])

    def fit(img: np.ndarray) -> np.ndarray:
        if img.shape[0] == h:
            return img
        scale = h / img.shape[0]
        return cv2.resize(
            img, (max(1, int(img.shape[1] * scale)), h), interpolation=cv2.INTER_AREA,
        )

    sample = np.hstack([fit(result.frames_l[0]), fit(result.frames_r[0])])
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(mp4), fourcc, max(fps, 8.0), (sample.shape[1], sample.shape[0]),
    )
    try:
        for fl, fr in zip(result.frames_l, result.frames_r):
            writer.write(np.hstack([fit(fl), fit(fr)]))
    finally:
        writer.release()

    payload: dict = {
        "call": result.call.value,
        "banner": result.banner,
        "n_frames": result.n_frames,
        "n_stereo": result.n_stereo,
        "crossing_xyz": list(result.crossing_xyz) if result.crossing_xyz else None,
        "path_xyz": [list(p) for p in result.path_xyz],
        "message": result.message,
        "video": mp4.name,
    }
    meta.write_text(json.dumps(payload, indent=2))
    result.saved_path = str(mp4)
    return str(mp4)


def _slug_title(title: str, *, fallback: str = "clip") -> str:
    raw = (title or "").strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    return (slug[:48] or fallback)


def save_kept_recording(
    result: EventResult,
    *,
    fps: float | None = None,
    out_root: Path | str | None = None,
    title: str = "",
    note: str = "",
    truth_label: str = "",
    call_correct: bool | None = None,
    place: str = "",
    verdict: str = "",
) -> str | None:
    """
    Keep a replay clip on disk for later (operator Save / K).

    Writes exports/stereo/saved/<name>_<stamp>_<call>/ with left.mp4, right.mp4,
    side_by_side.mp4 (plane/posts if already baked for replay), matching
    *_clean.mp4 when pre-bake frames were kept, still.png, call_packet.json,
    and meta.json — thesis-friendly Call packet.
    """
    if not result.frames_l or not result.frames_r:
        return None
    root = Path(out_root) if out_root else SAVED_DIR
    root.mkdir(parents=True, exist_ok=True)
    from scorejury import clip_catalog

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    call = getattr(result.call, "value", str(result.call or "clip"))
    place_slug = clip_catalog._slug(place) if place else ""
    if place_slug:
        try:
            clip_catalog.add_place(place_slug)
        except ValueError:
            place_slug = ""
    base_slug = _slug_title(title, fallback=f"event_{call}")
    slug = f"{place_slug}__{base_slug}" if place_slug else base_slug
    folder = root / f"{slug}_{stamp}_{call}"
    n = 1
    while folder.exists():
        folder = root / f"{slug}_{stamp}_{call}_{n}"
        n += 1
    folder.mkdir(parents=True, exist_ok=True)

    clip_fps = float(fps or getattr(result, "clip_fps", 0) or 15.0)
    clip_fps = float(np.clip(clip_fps, 8.0, 60.0))

    def _side_by_side(
        frames_l: list[np.ndarray], frames_r: list[np.ndarray],
    ) -> list[np.ndarray]:
        h = max(frames_l[0].shape[0], frames_r[0].shape[0])

        def fit(img: np.ndarray) -> np.ndarray:
            if img.shape[0] == h:
                return img
            scale = h / img.shape[0]
            return cv2.resize(
                img,
                (max(1, int(img.shape[1] * scale)), h),
                interpolation=cv2.INTER_AREA,
            )

        return [np.hstack([fit(fl), fit(fr)]) for fl, fr in zip(frames_l, frames_r)]

    left_path = folder / "left.mp4"
    right_path = folder / "right.mp4"
    side_path = folder / "side_by_side.mp4"
    _write_mp4(left_path, list(result.frames_l), clip_fps)
    _write_mp4(right_path, list(result.frames_r), clip_fps)
    sbs_frames = _side_by_side(result.frames_l, result.frames_r)
    _write_mp4(side_path, sbs_frames, clip_fps)

    # Still for thesis appendix — prefer a mid-clip / crossing-ish frame
    still_i = max(0, min(len(sbs_frames) - 1, len(sbs_frames) // 2))
    still_path = folder / "still.png"
    try:
        cv2.imwrite(str(still_path), sbs_frames[still_i])
    except Exception:  # noqa: BLE001
        still_path = None

    clean_l = list(getattr(result, "frames_l_clean", None) or [])
    clean_r = list(getattr(result, "frames_r_clean", None) or [])
    # Live / unbaked: frames are already clean — still write *_clean for a stable layout
    if (not clean_l or not clean_r) and not getattr(result, "planes_baked", False):
        clean_l = list(result.frames_l)
        clean_r = list(result.frames_r)

    left_clean = right_clean = side_clean = None
    if clean_l and clean_r and len(clean_l) == len(clean_r):
        left_clean = folder / "left_clean.mp4"
        right_clean = folder / "right_clean.mp4"
        side_clean = folder / "side_by_side_clean.mp4"
        _write_mp4(left_clean, clean_l, clip_fps)
        _write_mp4(right_clean, clean_r, clip_fps)
        _write_mp4(side_clean, _side_by_side(clean_l, clean_r), clip_fps)

    cross = list(result.crossing_xyz) if result.crossing_xyz else None
    packet = {
        "call": call,
        "banner": result.banner,
        "n_frames": result.n_frames or len(result.frames_l),
        "n_stereo": result.n_stereo,
        "clip_fps": clip_fps,
        "crossing_xyz": cross,
        "path_xyz": [list(p) for p in (result.path_xyz or [])],
        "crossing_uv_l": list(result.crossing_uv_l) if result.crossing_uv_l else None,
        "crossing_uv_r": list(result.crossing_uv_r) if result.crossing_uv_r else None,
        "message": result.message,
        "still": still_path.name if still_path else None,
        "still_frame_index": int(still_i),
        "kept_at": datetime.now().isoformat(timespec="seconds"),
    }
    (folder / "call_packet.json").write_text(
        json.dumps(packet, indent=2), encoding="utf-8",
    )

    title_clean = (title or "").strip()
    note_clean = (note or "").strip()
    truth = clip_catalog.normalize_outcome(truth_label)
    if verdict:
        verd = clip_catalog.normalize_verdict(verdict)
        call_correct = clip_catalog.verdict_to_bool(verd)
    else:
        verd = clip_catalog.normalize_verdict(call_correct)

    payload = {
        **packet,
        "title": title_clean,
        "operator_note": note_clean,
        "truth_label": truth or None,
        "outcome": truth or None,
        "place": place_slug or None,
        "verdict": verd,
        "call_correct": call_correct,
        "left": left_path.name,
        "right": right_path.name,
        "side_by_side": side_path.name,
        "left_clean": left_clean.name if left_clean else None,
        "right_clean": right_clean.name if right_clean else None,
        "side_by_side_clean": side_clean.name if side_clean else None,
        "planes_baked": bool(getattr(result, "planes_baked", False)),
        "call_packet": "call_packet.json",
    }
    (folder / "meta.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    result.saved_path = str(folder)
    return str(folder)


@dataclass
class _Job:
    dets: list[FrameDet]
    frames_l: list[np.ndarray]
    frames_r: list[np.ndarray]
    P1: np.ndarray
    P2: np.ndarray
    pos_l: np.ndarray
    pos_r: np.ndarray
    baseline: float
    fps: float
    z_plane: float = 0.0
    # Align mouth/bar UVs (far BOT, near BOT) for one-cam 2D cross fallback
    bar_l: tuple[tuple[float, float], tuple[float, float]] | None = None
    bar_r: tuple[tuple[float, float], tuple[float, float]] | None = None
    align_clicks: object | None = None  # plane.ClickState — full BOT+TOP pins
    # Optional quality retrack on the worker thread (keeps UI responsive)
    quality_retrack: bool = False
    model: object | None = None
    ball_classes: list | None = None
    imgsz: int = DEFAULT_IMGSZ
    conf: float = 0.08
    require_stereo: bool | None = None


class DecideWorker:
    """Single background worker with one pending slot (never drop the latest clip)."""

    def __init__(self) -> None:
        self._q: Queue = Queue(maxsize=1)
        self._lock = threading.Lock()
        self._busy = False
        self._pending: _Job | None = None
        self._latest: EventResult | None = None
        self._epoch = 0  # bumped by discard() so in-flight results are ignored
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="scorejury-decide", daemon=True)
        self._thread.start()

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy or self._pending is not None

    def submit(
        self,
        dets: list[FrameDet],
        frames_l: list[np.ndarray],
        frames_r: list[np.ndarray],
        P1: np.ndarray,
        P2: np.ndarray,
        pos_l: np.ndarray,
        pos_r: np.ndarray,
        baseline: float,
        fps: float,
        *,
        z_plane: float = 0.0,
        bar_l: tuple[tuple[float, float], tuple[float, float]] | None = None,
        bar_r: tuple[tuple[float, float], tuple[float, float]] | None = None,
        align_clicks: "plane.ClickState | None" = None,
        quality_retrack: bool = False,
        model=None,
        ball_classes: list | None = None,
        imgsz: int = DEFAULT_IMGSZ,
        conf: float = 0.08,
        require_stereo: bool | None = None,
    ) -> bool:
        """Queue job now, or keep as pending if worker is busy. Always accepts latest."""
        if bar_l is None and bar_r is None and align_clicks is not None:
            bar_l, bar_r = bar_uvs_from_align_clicks(align_clicks)
        job = _Job(
            dets=list(dets),
            frames_l=list(frames_l),
            frames_r=list(frames_r),
            P1=P1.copy(),
            P2=P2.copy(),
            pos_l=pos_l.copy(),
            pos_r=pos_r.copy(),
            baseline=float(baseline),
            fps=float(fps),
            z_plane=float(z_plane),
            bar_l=bar_l,
            bar_r=bar_r,
            align_clicks=align_clicks,
            quality_retrack=bool(quality_retrack),
            model=model,
            ball_classes=list(ball_classes) if ball_classes else None,
            imgsz=int(imgsz),
            conf=float(conf),
            require_stereo=require_stereo,
        )
        try:
            self._q.put_nowait(job)
            with self._lock:
                self._pending = None
            return True
        except Full:
            with self._lock:
                self._pending = job
            return False

    def pump(self) -> None:
        """Submit a stashed pending job once the queue has room."""
        with self._lock:
            job = self._pending
        if job is None:
            return
        try:
            self._q.put_nowait(job)
            with self._lock:
                if self._pending is job:
                    self._pending = None
        except Full:
            pass

    def pop_result(self) -> EventResult | None:
        with self._lock:
            out = self._latest
            self._latest = None
            return out

    def discard(self) -> None:
        """Drop queued/ready work; ignore any in-flight decide when it finishes."""
        with self._lock:
            self._epoch += 1
            self._pending = None
            self._latest = None
        while True:
            try:
                job = self._q.get_nowait()
            except Empty:
                break
            if job is None:
                # shutdown sentinel — put it back
                try:
                    self._q.put_nowait(None)  # type: ignore[arg-type]
                except Full:
                    pass
                break

    def shutdown(self) -> None:
        self._stop.set()
        try:
            self._q.put_nowait(None)  # type: ignore[arg-type]
        except Full:
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._q.get(timeout=0.2)
            except Empty:
                continue
            if job is None:
                break
            with self._lock:
                self._busy = True
                job_epoch = self._epoch
            try:
                dets = list(job.dets)
                if (
                    bool(getattr(job, "quality_retrack", False))
                    and getattr(job, "model", None) is not None
                    and job.frames_l
                    and job.frames_r
                ):
                    def _prog(_i: int, _n: int) -> bool:
                        with self._lock:
                            return job_epoch == self._epoch

                    try:
                        dets, st = track_clip_quality(
                            job.frames_l, job.frames_r,
                            model=job.model,
                            ball_classes=getattr(job, "ball_classes", None),
                            imgsz=int(getattr(job, "imgsz", DEFAULT_IMGSZ) or DEFAULT_IMGSZ),
                            conf=float(getattr(job, "conf", 0.08) or 0.08),
                            device=plane.resolve_yolo_device(),
                            P1=job.P1, P2=job.P2,
                            pos_l=job.pos_l, pos_r=job.pos_r,
                            require_stereo=getattr(job, "require_stereo", None),
                            on_progress=_prog,
                        )
                        print(
                            f"  · Retrack done  hits "
                            f"L={st.get('hits_l')} R={st.get('hits_r')} "
                            f"both={st.get('hits_both')} / {st.get('n')}"
                            f"  stereo_gate={st.get('stereo_gate')}"
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"  ! Quality retrack failed, using live dets: {exc}")
                        dets = list(job.dets)
                    with self._lock:
                        if job_epoch != self._epoch:
                            continue

                result = decide_from_dets(
                    dets, job.P1, job.P2, job.pos_l, job.pos_r, job.baseline,
                    z_plane=float(getattr(job, "z_plane", 0.0) or 0.0),
                    bar_l=getattr(job, "bar_l", None),
                    bar_r=getattr(job, "bar_r", None),
                    align_clicks=getattr(job, "align_clicks", None),
                    fps=float(job.fps) if job.fps else None,
                    wh=job.frames_l[0].shape[1::-1] if job.frames_l else None,
                )
                result.frames_l = job.frames_l
                result.frames_r = job.frames_r
                result.dets = dets
                result.n_frames = len(job.frames_l)
                result.clip_fps = float(job.fps)
                if len(job.frames_l) < MIN_TRACK_FRAMES:
                    result.call = EventCall.SHORT
                    result.banner = "TOO SHORT"
                    result.message = "clip too short"
                else:
                    try:
                        save_event(result, job.fps)
                    except Exception as exc:  # noqa: BLE001
                        result.message = f"{result.message}; save failed: {exc}"
                with self._lock:
                    if job_epoch == self._epoch:
                        self._latest = result
            finally:
                with self._lock:
                    self._busy = False


def phase_label(phase: PlayPhase, recording: bool = False) -> str:
    if phase == PlayPhase.WATCH:
        return "WATCH"
    if phase == PlayPhase.CONFIRM:
        return "CHECK"
    if phase == PlayPhase.RECORD:
        return "REC"
    return phase.name


def _yolo_light_frame(frame: np.ndarray) -> np.ndarray:
    """
    Optional dark boost for YOLO only — preserves colour.

    Gray→BGR CLAHE used to fire on mildly dark NOIR frames (median ~90) and
    wiped the football while amplifying static phantoms. Only boost when the
    frame is truly dark, and only on the LAB L channel so chroma stays intact.
    """
    if frame is None or frame.size == 0:
        return frame
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    med = float(np.median(gray[::4, ::4]))
    if med >= 70.0:
        return frame
    try:
        clip = 3.0 if med < 45.0 else 2.2
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(8, 8))
        l2 = clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge([l2, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    except Exception:  # noqa: BLE001
        return frame


def _merge_det_lists(*lists: list, iou_thresh: float = 0.55) -> list:
    """Union YOLO candidates from raw + boosted views (best conf wins)."""
    merged: list = []
    for dets in lists:
        for det in dets:
            cx, cy, conf, xyxy = det
            x1, y1, x2, y2 = (float(v) for v in xyxy[:4])
            replaced = False
            for j, prev in enumerate(merged):
                _pcx, _pcy, pconf, pxy = prev
                px1, py1, px2, py2 = (float(v) for v in pxy[:4])
                iw = max(0.0, min(x2, px2) - max(x1, px1))
                ih = max(0.0, min(y2, py2) - max(y1, py1))
                inter = iw * ih
                if inter <= 0.0:
                    continue
                union = (x2 - x1) * (y2 - y1) + (px2 - px1) * (py2 - py1) - inter
                if union <= 1e-6 or (inter / union) < iou_thresh:
                    continue
                if float(conf) > float(pconf):
                    merged[j] = det
                replaced = True
                break
            if not replaced:
                merged.append(det)
    merged.sort(key=lambda d: float(d[2]), reverse=True)
    return merged


def _frames_near_motion(moves_l: list, moves_r: list, pad: int) -> list[bool]:
    """Frames worth a full look: something moves in either camera within `pad`."""
    n = len(moves_l)
    near = [False] * n
    for i, (a, b) in enumerate(zip(moves_l, moves_r)):
        if a.blobs or b.blobs or a.shake or b.shake:
            near[max(0, i - pad):i + pad + 1] = [True] * (min(n, i + pad + 1) - max(0, i - pad))
    return near


def _yolo_batch_size(device: str | None) -> int:
    """Pictures per model call: what keeps the device busy without filling it."""
    dev = str(device or "cpu")
    return 16 if dev.isdigit() or dev.startswith("cuda") else 8 if dev == "mps" else 2


def _predict_all(model, images: list, batch: int, kw: dict) -> list:
    """model.predict in batches; halves them if the GPU runs out of memory."""
    out: list = []
    while len(out) < len(images):
        try:
            out.extend(model.predict(images[len(out):len(out) + batch], **kw))
        except Exception as exc:  # noqa: BLE001
            if batch > 1:
                batch //= 2
                continue
            print(f"  ! Ball model failed on a picture: {exc}")
            out.append(None)
    return out


class _FullFrameYolo:
    """
    Ball boxes for whole frames, worked out a batch of frames ahead.

    Raw colour is primary (the model is colour-trained). Truly dark frames get a
    brightened copy too, and those boxes are merged in.
    """

    def __init__(
        self, model, frames_l, frames_r, wanted: list[bool],
        *, soft_conf: float, ball_classes, imgsz: int, device: str | None,
    ) -> None:
        self._model = model
        self._sides = (frames_l, frames_r)
        self._wanted = wanted
        self._soft_conf = float(soft_conf)
        self._batch = _yolo_batch_size(device)
        self._kw: dict = dict(
            conf=float(soft_conf), imgsz=int(imgsz), verbose=False,
            device=device, max_det=8, iou=0.5,
        )
        if ball_classes:
            self._kw["classes"] = ball_classes
        self._done: dict[int, tuple[list, list]] = {}
        self.n_run = 0

    def get(self, i: int) -> tuple[list, list]:
        if not self._wanted[i]:
            return [], []
        if i not in self._done:
            ahead = [j for j in range(i, len(self._wanted)) if self._wanted[j]]
            self._run(ahead[: max(1, self._batch // 2)])
        return self._done.pop(i)

    def _run(self, idx: list[int]) -> None:
        self.n_run += len(idx)
        images, owner = [], []
        for j in idx:
            for side in (0, 1):
                frame = self._sides[side][j]
                images.append(frame)
                owner.append((j, side))
                boosted = _yolo_light_frame(frame)
                if boosted is not frame:
                    images.append(boosted)
                    owner.append((j, side))
        found: dict = {}
        for key, image, res in zip(
            owner, images, _predict_all(self._model, images, self._batch, self._kw),
        ):
            if res is not None:
                found.setdefault(key, []).append(
                    _dets_from_boxes(res.boxes, image.shape[:2], self._soft_conf)
                )
        for j in idx:
            self._done[j] = tuple(_merge_det_lists(*found.get((j, s), [])) for s in (0, 1))


def _dominant_motion_blob(motion):
    """Best ball-like mover — prefer this over wall flicker / tiny noise."""
    if motion is None or not motion.ready or not motion.blobs:
        return None
    ranked = [
        b for b in motion.blobs
        if float(b.area) >= OFFLINE_MOTION_MIN_AREA and float(b.compactness) >= 0.20
    ]
    if not ranked:
        ranked = list(motion.blobs)
    return max(
        ranked,
        key=lambda b: math.sqrt(max(float(b.area), 1.0)) * float(b.compactness),
    )


def _real_scene_motion(motion) -> bool:
    return bool(
        is_significant_motion(motion, min_area=OFFLINE_MOTION_MIN_AREA)
    )


def _gate_det_by_motion(
    det,
    motion,
    *,
    min_overlap: float | None = None,
    track_active: bool = False,
    prediction: tuple[float, float] | None = None,
    search_radius: float = OFFLINE_SEARCH_BASE,
):
    """Accept only dets that sit on motion (YOLO alone is never enough)."""
    if det is None or motion is None or not motion.ready:
        return None
    if motion.shake or not motion.blobs:
        return None
    if not track_active and not _real_scene_motion(motion):
        return None

    cx, cy, _conf, xyxy = det
    x1, y1, x2, y2 = (float(v) for v in xyxy[:4])
    need = float(
        min_overlap
        if min_overlap is not None
        else (OFFLINE_MOTION_OVERLAP_TRACK if track_active else OFFLINE_MOTION_OVERLAP)
    )
    ov = box_overlaps_motion(x1, y1, x2, y2, motion.blobs)
    if ov >= need:
        # Already locked: reject jumps far from prediction unless on dominant mover
        if track_active and prediction is not None:
            dist = math.hypot(float(cx) - prediction[0], float(cy) - prediction[1])
            dom = _dominant_motion_blob(motion)
            on_dom = (
                dom is not None
                and math.hypot(float(cx) - float(dom.cx), float(cy) - float(dom.cy))
                <= max(search_radius * 2.2, 280.0)
            )
            if dist > search_radius * 1.6 and not on_dom:
                return None
        return det

    # Motion blink: keep near prediction only when nothing clear is moving
    if (
        track_active
        and prediction is not None
        and not _real_scene_motion(motion)
        and math.hypot(float(cx) - prediction[0], float(cy) - prediction[1])
        <= search_radius * 1.35
    ):
        return det
    return None


def _motion_soft_dets(
    motion,
    *,
    shape_hw: tuple[int, int],
    prediction: tuple[float, float] | None,
    search_radius: float,
    soft_conf: float,
    track_active: bool = False,
) -> list:
    """
    Motion-only proposals for KEEP-ALIVE when a YOLO track already exists.

    Never used to cold-start a "ball" from random movement.
    """
    if not track_active or prediction is None:
        return []
    if motion is None or not motion.ready or motion.shake or not motion.blobs:
        return []
    out: list = []
    for blob in motion.blobs[:5]:
        if float(blob.compactness) < 0.28:
            continue
        w = float(blob.x2 - blob.x1)
        h = float(blob.y2 - blob.y1)
        if w < 6.0 or h < 6.0 or max(w / max(h, 1.0), h / max(w, 1.0)) > 2.2:
            continue
        dist = math.hypot(blob.cx - prediction[0], blob.cy - prediction[1])
        if dist > search_radius * 1.35:
            continue
        xyxy = np.array(
            [blob.x1, blob.y1, blob.x2, blob.y2], dtype=np.float64,
        )
        if not plane._plausible_ball_xyxy(xyxy, shape_hw):
            continue
        c = min(0.04, float(soft_conf) * 0.35)
        out.append((float(blob.cx), float(blob.cy), c, xyxy))
    return out


def _dets_from_boxes(boxes, shape_hw: tuple[int, int], min_conf: float) -> list:
    """All plausible ball boxes from one YOLO result (best-first)."""
    if boxes is None or len(boxes) == 0:
        return []
    boxes = boxes.cpu()  # one trip from the GPU, not one per number
    out: list = []
    order = boxes.conf.argsort(descending=True)
    for idx in order:
        i = int(idx)
        c = float(boxes.conf[i])
        if c < min_conf:
            continue
        xyxy = boxes.xyxy[i].numpy().astype(np.float64)
        if not plane._plausible_ball_xyxy(xyxy, shape_hw):
            continue
        cx = 0.5 * (xyxy[0] + xyxy[2])
        cy = 0.5 * (xyxy[1] + xyxy[3])
        out.append((float(cx), float(cy), c, xyxy))
    return out


class _RoiYolo:
    """
    YOLO on padded crops around movers, worked out a batch of frames ahead.
    Every crop is looked at on its own, so running early changes nothing.
    """

    def __init__(
        self, model, sides, moves, *, conf: float, ball_classes, device: str | None,
    ) -> None:
        self._model, self._sides, self._moves = model, sides, moves
        self._conf = max(0.06, float(conf) * 0.65)
        self._batch = 2 * _yolo_batch_size(device)
        self._kw: dict = dict(
            conf=self._conf, imgsz=ROI_IMGSZ, rect=False, verbose=False,
            max_det=3, device=device, iou=0.5,
        )
        if ball_classes:
            self._kw["classes"] = ball_classes
        self._found: dict[tuple[int, int, int], list] = {}  # (frame, side, blob)

    def near(
        self, side: int, i: int,
        *, prediction: tuple[float, float] | None, search_radius: float,
    ) -> list:
        """Balls in the crops nearest the track (or the biggest movers)."""
        blobs = self._moves[side][i].blobs
        picks = self._biggest(blobs)
        if prediction is not None:
            def away(b: int) -> float:
                return math.hypot(
                    blobs[b].cx - prediction[0], blobs[b].cy - prediction[1],
                )

            picks = [
                b for b in sorted(range(len(blobs)), key=away)[:ROI_MAX]
                if away(b) <= search_radius * 2.0
            ]
        if any((i, side, b) not in self._found for b in picks):
            self._run([(i, side, b) for b in picks if (i, side, b) not in self._found])
        return [det for b in picks for det in self._found[(i, side, b)]]

    @staticmethod
    def _biggest(blobs: list) -> list[int]:
        return sorted(range(len(blobs)), key=lambda b: blobs[b].area, reverse=True)[:ROI_MAX]

    def _run(self, need: list[tuple[int, int, int]]) -> None:
        i = need[0][0]
        for key in [k for k in self._found if k[0] < i]:
            del self._found[key]
        jobs = list(need)
        for j in range(i, len(self._moves[0])):  # fill the batch from frames ahead
            for side in (0, 1):
                jobs += [
                    (j, side, b) for b in self._biggest(self._moves[side][j].blobs)
                    if (j, side, b) not in self._found and (j, side, b) not in need
                ]
            if len(jobs) >= self._batch:
                break
        crops, origins = [], []
        for j, side, b in jobs[: max(self._batch, len(need))]:
            frame, blob = self._sides[side][j], self._moves[side][j].blobs[b]
            h, w = frame.shape[:2]
            pad = max(20, int(math.sqrt(blob.area) * 1.15))
            x1, y1 = max(0, blob.x1 - pad), max(0, blob.y1 - pad)
            x2, y2 = min(w, blob.x2 + pad), min(h, blob.y2 + pad)
            self._found[(j, side, b)] = []
            if x2 - x1 < 16 or y2 - y1 < 16:
                continue
            crops.append(frame[y1:y2, x1:x2])
            origins.append(((j, side, b), x1, y1, (h, w)))
        if not crops:
            return
        for (key, ox, oy, shape), res in zip(
            origins, _predict_all(self._model, crops, self._batch, self._kw),
        ):
            if res is None or res.boxes is None or len(res.boxes) == 0:
                continue
            boxes = res.boxes.cpu()
            for c, xyxy in zip(
                boxes.conf.tolist(), boxes.xyxy.numpy().astype(np.float64),
            ):
                xyxy = xyxy + (ox, oy, ox, oy)
                if c >= self._conf and plane._plausible_ball_xyxy(xyxy, shape):
                    self._found[key].append((
                        float(0.5 * (xyxy[0] + xyxy[2])), float(0.5 * (xyxy[1] + xyxy[3])),
                        float(c), xyxy,
                    ))


@dataclass
class _BallSideTrack:
    """Per-camera yellow-box lock for offline decide / Call replay."""

    kalman: BallKalman = field(default_factory=BallKalman)
    last: tuple | None = None
    misses: int = 0
    ema_w: float = 0.0
    ema_h: float = 0.0
    _pred: tuple[float, float] | None = None
    _static_hits: int = 0
    _history: list = field(default_factory=list)  # (cx, cy) recent path
    _box_hist: list = field(default_factory=list)  # provisional boxes for backfill
    confirmed: bool = False
    just_confirmed: bool = False
    _stereo_hits: int = 0
    pace: float = 1.0  # clip fps relative to TUNED_FPS

    def reset(self) -> None:
        self.kalman.reset()
        self.last = None
        self.misses = 0
        self.ema_w = 0.0
        self.ema_h = 0.0
        self._pred = None
        self._static_hits = 0
        self._history = []
        self._box_hist = []
        self.confirmed = False
        self.just_confirmed = False
        self._stereo_hits = 0

    @property
    def active(self) -> bool:
        return self.kalman.initialized and self.last is not None

    def begin_frame(self) -> tuple[tuple[float, float] | None, float]:
        self.just_confirmed = False
        if not self.kalman.initialized:
            self._pred = None
            return None, OFFLINE_SEARCH_BASE
        self._pred = self.kalman.predict()
        return self._pred, self.kalman.search_radius(
            base_radius=OFFLINE_SEARCH_BASE, max_radius=520.0, speed_scale=3.0
        )

    def _smooth_box(self, cx: float, cy: float, xyxy, conf: float) -> tuple:
        w = float(xyxy[2] - xyxy[0])
        h = float(xyxy[3] - xyxy[1])
        if self.ema_w <= 1.0:
            self.ema_w, self.ema_h = w, h
        else:
            self.ema_w = 0.7 * self.ema_w + 0.3 * w
            self.ema_h = 0.7 * self.ema_h + 0.3 * h
        # The averaged size only feeds coasting. Emit the box as measured: an
        # average lags a ball that is flying away and draws far too big.
        return float(cx), float(cy), float(conf), np.array(xyxy[:4], dtype=np.float64)

    def _trajectory_ok(self) -> bool:
        """True when recent centres move as a path, not jitter on one spot."""
        pts = self._history[-TRAJ_NEED_FRAMES:]
        if len(pts) < TRAJ_NEED_FRAMES:
            return False
        path = sum(
            math.hypot(x1 - x0, y1 - y0)
            for (x0, y0), (x1, y1) in zip(pts, pts[1:])
        )
        disp = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
        return disp >= TRAJ_MIN_DISP_PX or path >= TRAJ_MIN_PATH_PX

    def commit(
        self,
        det,
        motion=None,
        *,
        stereo_ok: bool = False,
        require_stereo: bool = False,
        frame_i: int = -1,
    ) -> tuple | None:
        """
        Update track. Emit a yellow box only after confirmation
        (trajectory + stereo when required). Provisional boxes are kept so
        early ball frames can be backfilled the moment we lock.
        """
        cx, cy, conf, xyxy = det
        if motion is not None and _real_scene_motion(motion):
            x1, y1, x2, y2 = (float(v) for v in xyxy[:4])
            if box_overlaps_motion(x1, y1, x2, y2, motion.blobs) < OFFLINE_MOTION_OVERLAP_TRACK:
                return None

        self.kalman.update(float(cx), float(cy))
        out = self._smooth_box(float(cx), float(cy), xyxy, float(conf))
        self.last = out
        self.misses = 0
        self._history.append((float(cx), float(cy)))
        self._box_hist.append((int(frame_i), out))
        keep = max(24, TRAJ_NEED_FRAMES * 8)
        if len(self._history) > keep:
            self._history = self._history[-keep:]
            self._box_hist = self._box_hist[-keep:]
        if stereo_ok:
            self._stereo_hits += 1

        # Still lock (posts / wall) after firm confirm — drop quickly
        if self.confirmed and self.kalman.speed_px < OFFLINE_MIN_SPEED_PX:
            self._static_hits += 1
            if self._static_hits >= 5:
                self.reset()
                return None
        else:
            self._static_hits = 0

        if not self.confirmed:
            stereo_ready = (not require_stereo) or self._stereo_hits >= 1
            if self._trajectory_ok() and stereo_ready:
                self.confirmed = True
                self.just_confirmed = True
            else:
                return None  # provisional — no box yet (backfilled on confirm)
        return out

    def take_backfill_boxes(self) -> list[tuple[int, object]]:
        """Provisional (frame_i, box) before the confirm frame."""
        if len(self._box_hist) < 2:
            return []
        return list(self._box_hist[:-1])

    def seed_xy_wh(self) -> tuple[float, float, float, float] | None:
        """Centre + size for motion-path backfill after lock."""
        if self.last is None:
            return None
        cx, cy, _c, xy = self.last
        w = max(8.0, float(xy[2] - xy[0]))
        h = max(8.0, float(xy[3] - xy[1]))
        if self.ema_w > 1.0:
            w, h = float(self.ema_w), float(self.ema_h)
        return float(cx), float(cy), w, h

    def _snap_to_motion(self, cx: float, cy: float, motion) -> tuple[float, float] | None:
        """Nearest ball-like mover, preferring the dominant blob."""
        if motion is None or not motion.ready or not motion.blobs:
            return None
        dom = _dominant_motion_blob(motion)
        chosen = None
        best_s = -1.0
        for blob in motion.blobs:
            if float(blob.area) < OFFLINE_MOTION_MIN_AREA * 0.5:
                continue
            dist = math.hypot(float(blob.cx) - cx, float(blob.cy) - cy)
            max_d = 320.0 if (dom is not None and blob is dom) else 180.0
            if dist > max_d:
                continue
            s = (
                float(blob.compactness) * 100.0
                + min(math.sqrt(max(float(blob.area), 1.0)), 60.0)
                - dist * 0.35
            )
            if dom is not None and blob is dom:
                s += 80.0
            if s > best_s:
                best_s = s
                chosen = blob
        if chosen is None or best_s <= 0.0:
            return None
        side = max(8.0, math.sqrt(max(float(chosen.area), 1.0)))
        self.ema_w = 0.6 * max(self.ema_w, side) + 0.4 * side
        self.ema_h = self.ema_w
        return float(chosen.cx), float(chosen.cy)

    def coast(
        self,
        motion=None,
        *,
        frame_hw: tuple[int, int] | None = None,
    ) -> tuple | None:
        """
        Keep box only after firm confirm when the ball is still in play.

        Coast box MUST move away from the last centre — wall debris / quiet
        scenes must never park the yellow box on the last seen spot.
        """
        if self.last is None or not self.confirmed:
            return None
        if motion is not None and motion.ready and motion.shake:
            self.reset()
            return None
        if self._pred is None:
            self.reset()
            return None

        lx = float(self.last[0])
        ly = float(self.last[1])
        cx, cy = float(self._pred[0]), float(self._pred[1])
        _, _, conf, _lxy = self.last

        if frame_hw is not None:
            fh, fw = int(frame_hw[0]), int(frame_hw[1])
            if cx < 0.0 or cy < 0.0 or cx > float(fw - 1) or cy > float(fh - 1):
                self.reset()
                return None

        has_motion = motion is not None and _real_scene_motion(motion)
        if has_motion:
            snapped = self._snap_to_motion(cx, cy, motion)
            if snapped is None:
                # YOLO miss + no ball-like mover under the pred → gone
                self.reset()
                return None
            cx, cy = snapped
        elif self.kalman.speed_px < OFFLINE_MIN_SPEED_PX * 3.0:
            self.reset()
            return None

        # Hard rule: never emit a coast box that sits on the last centre
        if math.hypot(cx - lx, cy - ly) < 10.0:
            self.reset()
            return None

        if self.ema_w <= 1.0:
            hw = hh = 12.0
        else:
            hw, hh = 0.5 * self.ema_w, 0.5 * self.ema_h
        if frame_hw is not None:
            fh, fw = int(frame_hw[0]), int(frame_hw[1])
            x1, y1, x2, y2 = cx - hw, cy - hh, cx + hw, cy + hh
            vis_w = max(0.0, min(x2, float(fw)) - max(x1, 0.0))
            vis_h = max(0.0, min(y2, float(fh)) - max(y1, 0.0))
            if vis_w * vis_h < 0.25 * (2.0 * hw) * (2.0 * hh):
                self.reset()
                return None
        xyxy = np.array([cx - hw, cy - hh, cx + hw, cy + hh], dtype=np.float64)
        out = (float(cx), float(cy), float(conf), xyxy)
        self.last = out
        return out

    def miss(
        self,
        motion=None,
        *,
        frame_hw: tuple[int, int] | None = None,
    ) -> tuple | None:
        self.misses += 1
        # Brief hold for mid-flight YOLO flicker only
        hold = TRAJ_NEED_FRAMES + 2 if not self.confirmed else min(OFFLINE_HOLD_MISSES, 6)
        hold = round(hold * self.pace)
        if self.kalman.speed_px < OFFLINE_MIN_SPEED_PX * 2.0:
            hold = min(hold, 1)
        if self.misses > hold:
            self.reset()
            return None
        return self.coast(motion, frame_hw=frame_hw)


def _motion_blob_candidates(motion, top_k: int = 4) -> list:
    """Ball-like movers this frame (for backward path association)."""
    if motion is None or not motion.ready or not motion.blobs:
        return []
    ranked = [
        b for b in motion.blobs
        if float(b.area) >= OFFLINE_MOTION_MIN_AREA * 0.45
        and float(b.compactness) >= 0.18
    ]
    if not ranked:
        ranked = list(motion.blobs)
    ranked.sort(
        key=lambda b: math.sqrt(max(float(b.area), 1.0)) * float(b.compactness),
        reverse=True,
    )
    return ranked[: max(1, int(top_k))]


def _det_from_motion_blob(blob, w: float, h: float, conf: float = 0.05) -> tuple:
    cx, cy = float(blob.cx), float(blob.cy)
    side = max(8.0, math.sqrt(max(float(blob.area), 1.0)))
    bw = float(w) if w > 1.0 else side
    bh = float(h) if h > 1.0 else side
    hw, hh = 0.5 * bw, 0.5 * bh
    xyxy = np.array([cx - hw, cy - hh, cx + hw, cy + hh], dtype=np.float64)
    return cx, cy, float(conf), xyxy


def _backfill_motion_path(
    dets: list[FrameDet],
    trail: list,
    *,
    side: str,
    seed_cx: float,
    seed_cy: float,
    box_w: float,
    box_h: float,
    confirm_i: int,
    max_back: int = MOTION_BACKFILL_MAX,
) -> int:
    """
    Once a ball is locked, walk motion blobs backward and paint boxes on
    earlier frames that were movers but not yet labelled as ball.
    """
    cx, cy = float(seed_cx), float(seed_cy)
    filled = 0
    gate = float(MOTION_BACKFILL_GATE_PX)
    misses = 0
    for fi in range(int(confirm_i) - 1, max(-1, int(confirm_i) - max_back - 1), -1):
        if fi < 0 or fi >= len(dets) or fi >= len(trail):
            break
        blobs = trail[fi] or []
        if not blobs:
            misses += 1
            if misses >= 2:
                break
            gate *= 1.2
            continue
        best = None
        best_d = 1e9
        for b in blobs:
            d = math.hypot(float(b.cx) - cx, float(b.cy) - cy)
            if d < best_d:
                best_d = d
                best = b
        if best is None or best_d > gate:
            break
        misses = 0
        gate = float(MOTION_BACKFILL_GATE_PX)
        box = _det_from_motion_blob(best, box_w, box_h)
        old = dets[fi]
        if side == "l":
            if old.det_l is None:
                dets[fi] = FrameDet(det_l=box, det_r=old.det_r)
                filled += 1
            else:
                box = old.det_l
        else:
            if old.det_r is None:
                dets[fi] = FrameDet(det_l=old.det_l, det_r=box)
                filled += 1
            else:
                box = old.det_r
        cx, cy = float(box[0]), float(box[1])
    return filled


def _score_det(
    det,
    prediction: tuple[float, float] | None,
    search_radius: float,
    motion,
) -> float | None:
    """Score gated dets: motion overlap + YOLO conf + pull to dominant mover."""
    cx, cy, conf, xyxy = det
    if motion is None or not motion.ready or not motion.blobs:
        return None
    x1, y1, x2, y2 = (float(v) for v in xyxy[:4])
    ov = box_overlaps_motion(x1, y1, x2, y2, motion.blobs)
    if ov < OFFLINE_MOTION_OVERLAP_TRACK:
        return None
    score = 800.0 * ov + float(conf) * 700.0
    dom = _dominant_motion_blob(motion)
    if dom is not None:
        d_dom = math.hypot(float(cx) - float(dom.cx), float(cy) - float(dom.cy))
        if d_dom > 260.0 and _real_scene_motion(motion):
            return None
        score += max(0.0, 450.0 - d_dom * 2.5)
    if prediction is not None:
        dist = math.hypot(float(cx) - prediction[0], float(cy) - prediction[1])
        near_dom = (
            dom is not None
            and math.hypot(float(cx) - float(dom.cx), float(cy) - float(dom.cy)) <= 120.0
        )
        if dist > search_radius * 1.6 and not near_dom:
            return None
        score -= dist * 2.5
    return score


def _rank_tracked_dets(
    candidates: list,
    motion,
    *,
    prediction: tuple[float, float] | None,
    search_radius: float,
    track_active: bool,
    top_k: int = STEREO_CAND_TOP,
) -> list:
    """Best-first gated candidates for one side."""
    if not track_active and not _real_scene_motion(motion):
        return []
    ranked: list[tuple[float, object]] = []
    for det in candidates:
        gated = _gate_det_by_motion(
            det, motion,
            track_active=track_active,
            prediction=prediction,
            search_radius=search_radius,
        )
        if gated is None:
            continue
        score = _score_det(gated, prediction, search_radius, motion)
        if score is None:
            continue
        ranked.append((float(score), gated))
    ranked.sort(key=lambda t: t[0], reverse=True)
    return [d for _s, d in ranked[: max(1, int(top_k))]]


def _stereo_dets_agree(
    det_l,
    det_r,
    P1: np.ndarray,
    P2: np.ndarray,
    pos_l: np.ndarray,
    pos_r: np.ndarray,
) -> bool:
    """True when L/R boxes triangulate as the same 3D point."""
    if det_l is None or det_r is None:
        return False
    try:
        return plane.estimate_ball_xyz(
            det_l, det_r, P1, P2, pos_l, pos_r, face_correct=True,
        ) is not None
    except Exception:  # noqa: BLE001
        return False


def _motion_overlap_det(det, motion) -> float:
    if det is None or motion is None or not motion.ready or not motion.blobs:
        return 0.0
    _cx, _cy, _c, xyxy = det
    x1, y1, x2, y2 = (float(v) for v in xyxy[:4])
    return float(box_overlaps_motion(x1, y1, x2, y2, motion.blobs))


def _score_stereo_pair(
    det_l,
    det_r,
    motion_l,
    motion_r,
    *,
    score_l: float,
    score_r: float,
) -> float:
    """
    Rank triangulating L/R pairs.

    Static landmarks often triangulate cleanly (posts, brackets) and used to
    win "first agreeing pair", then get motion-rejected → 0 locks while the
    real ball never gets tried. Prefer pairs that sit on movers + conf.
    """
    ov_l = _motion_overlap_det(det_l, motion_l)
    ov_r = _motion_overlap_det(det_r, motion_r)
    conf_l = float(det_l[2]) if det_l is not None else 0.0
    conf_r = float(det_r[2]) if det_r is not None else 0.0
    return (
        1200.0 * min(ov_l, ov_r)
        + 600.0 * (ov_l + ov_r)
        + 500.0 * (conf_l + conf_r)
        + 0.25 * (float(score_l) + float(score_r))
    )


def _wrong_start(track: _BallSideTrack, cands: list, motion, pred, radius: float) -> bool:
    """
    True when a track not yet confirmed follows something weak while the model is
    sure of a moving ball out of its reach (it locked on before the ball came in).
    """
    if track.confirmed or not track.active or pred is None:
        return False
    near, far = float(track.last[2]), 0.0
    for det in cands:
        conf = float(det[2])
        if math.hypot(float(det[0]) - pred[0], float(det[1]) - pred[1]) <= radius:
            near = max(near, conf)
        elif _motion_overlap_det(det, motion) >= OFFLINE_MOTION_OVERLAP:
            far = max(far, conf)
    return far >= TAKEOVER_CONF and far >= near + TAKEOVER_MARGIN


def _pick_stereo_pair(
    cands_l: list,
    cands_r: list,
    motion_l,
    motion_r,
    *,
    pred_l,
    pred_r,
    rad_l: float,
    rad_r: float,
    track_l_active: bool,
    track_r_active: bool,
    confirmed_l: bool,
    confirmed_r: bool,
    P1: np.ndarray | None,
    P2: np.ndarray | None,
    pos_l: np.ndarray | None,
    pos_r: np.ndarray | None,
    allow_mono: bool = False,
) -> tuple[object | None, object | None, bool]:
    """
    Choose L/R dets. Prefer the best stereo-agreeing pair when geometry exists.

    Cold-start stereo locks must sit on motion on both sides — otherwise a
    triangulating static phantom steals the slot and the moving ball is skipped.
    """
    ranked_l = _rank_tracked_dets(
        cands_l, motion_l, prediction=pred_l, search_radius=rad_l,
        track_active=track_l_active,
    )
    ranked_r = _rank_tracked_dets(
        cands_r, motion_r, prediction=pred_r, search_radius=rad_r,
        track_active=track_r_active,
    )
    have_stereo = (
        P1 is not None and P2 is not None
        and pos_l is not None and pos_r is not None
    )
    if have_stereo and ranked_l and ranked_r:
        best: tuple[float, object, object] | None = None
        cold = not (confirmed_l or confirmed_r or track_l_active or track_r_active)
        for dl in ranked_l:
            for dr in ranked_r:
                if not _stereo_dets_agree(dl, dr, P1, P2, pos_l, pos_r):
                    continue
                ov_l = _motion_overlap_det(dl, motion_l)
                ov_r = _motion_overlap_det(dr, motion_r)
                if cold and (
                    ov_l < OFFLINE_MOTION_OVERLAP
                    or ov_r < OFFLINE_MOTION_OVERLAP
                ):
                    continue
                pair_score = _score_stereo_pair(
                    dl, dr, motion_l, motion_r,
                    score_l=float(dl[2]), score_r=float(dr[2]),
                )
                if best is None or pair_score > best[0]:
                    best = (pair_score, dl, dr)
        if best is not None:
            return best[1], best[2], True

    pick_l = ranked_l[0] if ranked_l else None
    pick_r = ranked_r[0] if ranked_r else None
    if have_stereo:
        if not (allow_mono or confirmed_l or confirmed_r):
            return None, None, False
        return (
            pick_l if (allow_mono or confirmed_l) else None,
            pick_r if (allow_mono or confirmed_r) else None,
            False,
        )
    return pick_l, pick_r, False


def _clear_exit_freeze_boxes(
    dets: list[FrameDet],
    *,
    freeze_px: float = 10.0,
) -> None:
    """
    Drop trailing boxes that sit on the last in-frame centre after the ball
    left. Coast/YOLO can re-lock wall debris at that spot for several frames.
    """
    for side in ("l", "r"):
        centres: list[tuple[int, float, float]] = []
        for i, fd in enumerate(dets):
            det = fd.det_l if side == "l" else fd.det_r
            if det is None:
                continue
            try:
                centres.append((i, float(det[0]), float(det[1])))
            except (TypeError, ValueError, IndexError):
                continue
        if len(centres) < 2:
            continue
        # Last sample that still moved ≥ freeze_px from the previous hit
        last_move_k = 0
        for k in range(1, len(centres)):
            _i, x, y = centres[k]
            _pi, px, py = centres[k - 1]
            if math.hypot(x - px, y - py) >= freeze_px:
                last_move_k = k
        # Keep that last real sighting; drop trailing parked duplicates
        for k in range(last_move_k + 1, len(centres)):
            fi = centres[k][0]
            old = dets[fi]
            if side == "l":
                dets[fi] = FrameDet(det_l=None, det_r=old.det_r)
            else:
                dets[fi] = FrameDet(det_l=old.det_l, det_r=None)


def _drop_stray_sightings(dets: list[FrameDet], pace: float = 1.0) -> list[FrameDet]:
    """
    Clear detections well apart in time from the shot that only one camera made
    (a head or hand early in the clip). They can't give a 3D point, and the
    trail would draw a line to them.
    """
    seen = [i for i, fd in enumerate(dets) if fd.det_l is not None or fd.det_r is not None]
    groups: list[list[int]] = []
    for i in seen:
        if groups and i - groups[-1][-1] <= STRAY_GAP_FRAMES * pace:
            groups[-1].append(i)
        else:
            groups.append([i])
    solid = [any(_both_cams_solid(dets[i]) for i in g) for g in groups]
    if not any(solid):
        return dets
    stray = {i for g, ok in zip(groups, solid) if not ok for i in g}
    return [FrameDet() if i in stray else fd for i, fd in enumerate(dets)]


def track_clip_quality(
    frames_l: list[np.ndarray],
    frames_r: list[np.ndarray],
    *,
    model,
    ball_classes: list[int] | None = None,
    imgsz: int = DEFAULT_IMGSZ,
    conf: float = 0.08,
    device: str | None = None,
    P1: np.ndarray | None = None,
    P2: np.ndarray | None = None,
    pos_l: np.ndarray | None = None,
    pos_r: np.ndarray | None = None,
    require_stereo: bool | None = None,
    on_progress=None,
    fps: float | None = None,
    finder=None,
) -> tuple[list[FrameDet], dict]:
    """
    Full-quality ball track over a finished clip (recording / replay / decide).

    YOLO runs on every frame near any movement, in batches; frames from a still
    stretch can't hold a ball in flight and are passed over.
    Firm yellow boxes need a short consistent trajectory; when P1/P2 are
    provided, a stereo-agreeing L/R pair is required before the first lock
    unless require_stereo=False (stacked / looking-up goals).

    on_progress(i, n) → False aborts early (Quit during retrack).
    finder (motion_finder.MotionFinder) gives the boxes instead of the model.
    """
    n = min(len(frames_l), len(frames_r))
    if n < 1:
        return [], {"n": 0, "hits_l": 0, "hits_r": 0, "hits_both": 0}

    pace = _pace(fps)
    imgsz = max(640, int(imgsz))
    soft_conf = max(OFFLINE_SOFT_CONF, min(float(conf), 0.12))
    yolo_device = plane.resolve_yolo_device(device) if finder is None else None
    have_geom = (
        P1 is not None and P2 is not None
        and pos_l is not None and pos_r is not None
    )
    if require_stereo is None:
        require_stereo = bool(have_geom)
    else:
        require_stereo = bool(require_stereo) and have_geom
    allow_mono = not require_stereo
    motion_l = SkyMotionDetector(
        warmup_frames=5,
        min_blob_area=28.0,
        max_blob_area=28000.0,
        diff_threshold=18,
        max_mask_frac=0.14,
        min_compactness=0.18,
    )
    motion_r = SkyMotionDetector(
        warmup_frames=5,
        min_blob_area=28.0,
        max_blob_area=28000.0,
        diff_threshold=18,
        max_mask_frac=0.14,
        min_compactness=0.18,
    )
    track_l = _BallSideTrack(pace=pace)
    track_r = _BallSideTrack(pace=pace)
    dets: list[FrameDet] = []
    trail_l: list = []
    trail_r: list = []
    hits_l = hits_r = hits_both = 0

    def _side_candidates(
        side, i, frame, motion, prediction, search_r, *, track_active: bool, confirmed: bool,
    ):
        cands: list = []
        if motion is None or not motion.ready:
            return cands
        # Crop YOLO around movers (needs model confirmation — not motion alone)
        if motion.blobs or is_significant_motion(motion) or track_active:
            cands.extend(
                roi_yolo.near(
                    side, i, prediction=prediction, search_radius=search_r,
                )
            )
        # Motion-soft only after firm lock (keep-alive), never cold-start
        if confirmed:
            cands.extend(
                _motion_soft_dets(
                    motion, shape_hw=frame.shape[:2], prediction=prediction,
                    search_radius=search_r, soft_conf=soft_conf,
                    track_active=True,
                )
            )
        return cands

    def _movement(detector, frames) -> list:
        return [detector.process(frames[i]) for i in range(n)]

    # The cameras don't depend on each other here, and OpenCV runs outside the GIL
    with ThreadPoolExecutor(2) as pool:
        moves_l, moves_r = pool.map(
            _movement, (motion_l, motion_r), (frames_l, frames_r),
        )
    if finder is not None:
        if have_geom:
            finder.keep_ball(P1, P2, pos_l, pos_r, float(plane.BALL_RADIUS_M))
        full_yolo = roi_yolo = ReadyBoxes(finder)
    else:
        full_yolo = _FullFrameYolo(
            model, frames_l, frames_r,
            _frames_near_motion(moves_l, moves_r, round(MOTION_PAD_FRAMES * pace)),
            soft_conf=soft_conf, ball_classes=ball_classes, imgsz=imgsz, device=yolo_device,
        )
        roi_yolo = _RoiYolo(
            model, (frames_l, frames_r), (moves_l, moves_r),
            conf=soft_conf, ball_classes=ball_classes, device=yolo_device,
        )

    for frame_i_prog in range(n):
        view_l, view_r = frames_l[frame_i_prog], frames_r[frame_i_prog]
        if on_progress is not None and frame_i_prog % 2 == 0:
            try:
                if not on_progress(frame_i_prog, n):
                    break
            except Exception:  # noqa: BLE001
                pass
        res_l, res_r = moves_l[frame_i_prog], moves_r[frame_i_prog]
        trail_l.append(_motion_blob_candidates(res_l))
        trail_r.append(_motion_blob_candidates(res_r))

        # Drop a stuck lock before predicting if motion clearly moved elsewhere
        for tr, res in ((track_l, res_l), (track_r, res_r)):
            if not tr.active or tr.last is None or not _real_scene_motion(res):
                continue
            _cx, _cy, _c, xy = tr.last
            ov = box_overlaps_motion(
                float(xy[0]), float(xy[1]), float(xy[2]), float(xy[3]), res.blobs,
            )
            if ov < OFFLINE_MOTION_OVERLAP_TRACK:
                tr.reset()

        pred_l, rad_l = track_l.begin_frame()
        pred_r, rad_r = track_r.begin_frame()
        # Colour frames for ROI + full YOLO (gray CLAHE was killing the ball)
        cands_l = _side_candidates(
            0, frame_i_prog, view_l, res_l, pred_l, rad_l,
            track_active=track_l.active, confirmed=track_l.confirmed,
        )
        cands_r = _side_candidates(
            1, frame_i_prog, view_r, res_r, pred_r, rad_r,
            track_active=track_r.active, confirmed=track_r.confirmed,
        )
        full_l, full_r = full_yolo.get(frame_i_prog)
        cands_l.extend(full_l)
        cands_r.extend(full_r)
        if _wrong_start(track_l, cands_l, res_l, pred_l, rad_l):
            track_l.reset()
            pred_l, rad_l = track_l.begin_frame()
        if _wrong_start(track_r, cands_r, res_r, pred_r, rad_r):
            track_r.reset()
            pred_r, rad_r = track_r.begin_frame()

        pick_l, pick_r, stereo_ok = _pick_stereo_pair(
            cands_l, cands_r, res_l, res_r,
            pred_l=pred_l, pred_r=pred_r,
            rad_l=rad_l, rad_r=rad_r,
            track_l_active=track_l.active,
            track_r_active=track_r.active,
            confirmed_l=track_l.confirmed,
            confirmed_r=track_r.confirmed,
            P1=P1, P2=P2, pos_l=pos_l, pos_r=pos_r,
            allow_mono=allow_mono,
        )

        frame_i = len(dets)
        hw_l = view_l.shape[:2]
        hw_r = view_r.shape[:2]
        last_det_l = (
            track_l.commit(
                pick_l, res_l,
                stereo_ok=bool(stereo_ok and require_stereo),
                require_stereo=require_stereo and not track_l.confirmed,
                frame_i=frame_i,
            )
            if pick_l is not None
            else track_l.miss(res_l, frame_hw=hw_l)
        )
        last_det_r = (
            track_r.commit(
                pick_r, res_r,
                stereo_ok=bool(stereo_ok and require_stereo),
                require_stereo=require_stereo and not track_r.confirmed,
                frame_i=frame_i,
            )
            if pick_r is not None
            else track_r.miss(res_r, frame_hw=hw_r)
        )
        def _apply_confirm_backfill(track: _BallSideTrack, side: str, trail: list) -> None:
            # 1) YOLO provisional boxes from the lock build-up
            for fi, box in track.take_backfill_boxes():
                if not (0 <= fi < len(dets)):
                    continue
                old = dets[fi]
                if side == "l":
                    if old.det_l is None and box is not None:
                        dets[fi] = FrameDet(det_l=box, det_r=old.det_r)
                        nonlocal_hits[0] += 1
                        if old.det_r is not None:
                            nonlocal_hits[2] += 1
                else:
                    if old.det_r is None and box is not None:
                        dets[fi] = FrameDet(det_l=old.det_l, det_r=box)
                        nonlocal_hits[1] += 1
                        if old.det_l is not None:
                            nonlocal_hits[2] += 1
            # 2) Motion path before first YOLO — entry frames of the same mover
            seed = track.seed_xy_wh()
            if seed is None:
                return
            sx, sy, bw, bh = seed
            filled = _backfill_motion_path(
                dets, trail,
                side=side,
                seed_cx=sx, seed_cy=sy,
                box_w=bw, box_h=bh,
                confirm_i=frame_i,
                max_back=round(MOTION_BACKFILL_MAX * pace),
            )
            if side == "l":
                nonlocal_hits[0] += filled
            else:
                nonlocal_hits[1] += filled

        # mutable counters so nested helper can update hits
        nonlocal_hits = [0, 0, 0]
        if track_l.just_confirmed:
            _apply_confirm_backfill(track_l, "l", trail_l)
            hits_l += nonlocal_hits[0]
            hits_both += nonlocal_hits[2]
        if track_r.just_confirmed:
            nonlocal_hits = [0, 0, 0]
            _apply_confirm_backfill(track_r, "r", trail_r)
            hits_r += nonlocal_hits[1]
            hits_both += nonlocal_hits[2]

        if last_det_l is not None:
            hits_l += 1
        if last_det_r is not None:
            hits_r += 1
        if last_det_l is not None and last_det_r is not None:
            hits_both += 1
        dets.append(FrameDet(det_l=last_det_l, det_r=last_det_r))

    if finder is not None:
        # It looked at every mover already, so a box it didn't give isn't the ball
        def given(side: int, i: int, det):
            near = det is not None and any(
                math.hypot(b[0] - det[0], b[1] - det[1]) < 12 for b in finder.boxes(side, i)
            )
            return det if near else None

        dets = [FrameDet(given(0, i, fd.det_l), given(1, i, fd.det_r)) for i, fd in enumerate(dets)]

    _clear_exit_freeze_boxes(dets)

    # Snap boxes to the ball's real edge; drops motion-only boxes with no ball
    if finder is None:  # the finder measures the edge itself
        sides = [
            refine_track([fd.det_l for fd in dets], frames_l),
            refine_track([fd.det_r for fd in dets], frames_r),
        ]
        dets = [FrameDet(det_l=a, det_r=b) for a, b in zip(*sides)]
    dets = _drop_stray_sightings(dets, pace)
    hits_l = sum(fd.det_l is not None for fd in dets)
    hits_r = sum(fd.det_r is not None for fd in dets)
    hits_both = sum(
        fd.det_l is not None and fd.det_r is not None for fd in dets
    )

    stats = {
        "n": n,
        "hits_l": hits_l,
        "hits_r": hits_r,
        "hits_both": hits_both,
        "imgsz": imgsz,
        "conf": soft_conf,
        "device": yolo_device,
        "yolo_frames": full_yolo.n_run,
        "traj_frames": TRAJ_NEED_FRAMES,
        "stereo_gate": bool(require_stereo),
    }
    return dets, stats


