"""
In-process session manager for the React UI.

Owns the USB cameras / demo VideoCaptures. Source switches
always go through stop() → open(). Broadcasts JPEG frames + state over WS.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from scorejury import cam_orient
from scorejury import stereo_plane_calib as plane
from scorejury.charuco_board import save_side_to_store
from scorejury.demo_clip import LENS_PRACTICE, DemoClip, get_demo, list_demos
from scorejury.event_pipeline import (
    TUNED_FPS,
    EventCall,
    EventResult,
    save_event,
    save_kept_recording,
)
from scorejury.fsio import write_json_atomic
from scorejury.lens_calib import (
    CamIntrinsics, LensStore, load_lens_calib, load_saved_lenses, undistort_pair, use_clip_lenses,
)
from scorejury.lens_capture import LensPictures, lens_difference
from scorejury.local_cams import CameraPair, Clip, find_cameras
from scorejury.motion_finder import MotionFinder
from scorejury.ortho_view import build_scene
from scorejury.referee import RefereeFeed
from scorejury.settings import AppSettings, apply_settings, get_settings, resolve_goal_rig
from scorejury import ui as ui_helpers
from scorejury.app_common import should_open_instant_replay
from scorejury.web_errors import (
    KEEP_NO_FRAMES,
    SOURCE_BUSY,
    align_need_more,
    align_wrong_side,
    cam_open_failed,
    demo_missing,
)
from scorejury.web_log import LOG

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPORTS = PROJECT_ROOT / "exports" / "stereo"
BALL_MODEL = PROJECT_ROOT / "models" / "football_yolov8n.pt"
# Posts marked on a demo clip are kept apart from the real cameras' plane.json
DEMO_PLANES = EXPORTS / "demo_planes"
# Recorded clips held while another is checked or on screen (~0.5 GB each)
MAX_WAITING_CLIPS = 2
LIVE_VIEW_GAP_S = 0.055
IDLE_VIEW_GAP_S = 0.5  # nobody is looking at the pictures
REPLAY_TICK_S = 1.0 / 30.0
MAX_DEMO_FRAMES = 400
# Replays from the cameras keep this much either side of the ball
REPLAY_PAD_S = 1.0
# How slow the automatic speed goes at the line
AUTO_SLOW = 0.125


def rig_cameras(data: dict, clicks: plane.ClickState, s: AppSettings, wh: tuple[int, int]):
    """Both cameras worked out from the marked posts: (P1, P2, left position, right position)."""
    from scorejury import stereo_config as scfg
    from scorejury.cam_angles import stereo_projs

    pos_l, pos_r = (
        np.asarray(p, dtype=np.float64)
        for p in scfg.camera_positions(float(s.baseline_m), float(s.behind_m))
    )
    h_left = float(data.get("h_left_deg", data.get("h_angle_deg", s.h_angle_deg)))
    h_right = float(data.get("h_right_deg", -abs(s.h_angle_deg)))
    focal = float(data.get("focal_px", scfg.FOCAL_FX_SPEC))
    P1, P2 = stereo_projs(
        clicks, pos_l=pos_l, pos_r=pos_r,
        nominal=(h_left, h_right, float(data.get("v_angle_deg", s.v_angle_deg))),
        focal_l=focal, focal_r=focal, wh_l=wh, wh_r=wh,
        click_wh=(int(data.get("image_width") or wh[0]), int(data.get("image_height") or wh[1])),
    )
    return P1, P2, pos_l, pos_r


class _UprightFrames(Sequence):
    """
    A recorded clip as upright, straightened colour pictures, made on request.
    Holding them all ready would take over 2 GB for a few seconds at 60 fps.
    """

    def __init__(self, raws: list[np.ndarray], side: str, orient) -> None:
        self._raws, self._side, self._orient = raws, side, orient
        self._lens = load_lens_calib()

    def __len__(self) -> int:
        return len(self._raws)

    def __getitem__(self, i):
        if isinstance(i, slice):
            part = _UprightFrames(self._raws[i], self._side, self._orient)
            return part
        raw = self._raws[i]
        if raw.ndim == 2:
            raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        return self._lens.undistort(
            cam_orient.orient_side(raw, self._side, self._orient), self._side,
        )


def _around_the_ball(dets: list, fps: float) -> slice:
    """The part of a clip worth replaying; all of it if the ball was never seen."""
    seen = [i for i, fd in enumerate(dets) if fd.det_l is not None or fd.det_r is not None]
    if not seen:
        return slice(0, len(dets))
    pad = round(REPLAY_PAD_S * fps)
    return slice(max(0, seen[0] - pad), seen[-1] + pad + 1)


def _jpeg(frame: np.ndarray, quality: int = 75) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return b""
    return buf.tobytes()


def _letterbox_click(
    x: float,
    y: float,
    view_w: int,
    view_h: int,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int] | None:
    """Map a click on the drawn picture, letterboxed or not → source frame pixels."""
    if view_w <= 0 or view_h <= 0 or frame_w <= 0 or frame_h <= 0:
        return None
    scale = min(view_w / frame_w, view_h / frame_h)
    disp_w = frame_w * scale
    disp_h = frame_h * scale
    ox = (view_w - disp_w) * 0.5
    oy = (view_h - disp_h) * 0.5
    if x < ox or y < oy or x > ox + disp_w or y > oy + disp_h:
        return None
    fx = int(round((x - ox) / scale))
    fy = int(round((y - oy) / scale))
    fx = max(0, min(frame_w - 1, fx))
    fy = max(0, min(frame_h - 1, fy))
    return fx, fy


@dataclass
class AlignClicks:
    far_l: list[tuple[int, int]] = field(default_factory=list)
    far_r: list[tuple[int, int]] = field(default_factory=list)
    near_l: list[tuple[int, int]] = field(default_factory=list)
    near_r: list[tuple[int, int]] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        return {
            "far_l": len(self.far_l),
            "far_r": len(self.far_r),
            "near_l": len(self.near_l),
            "near_r": len(self.near_r),
        }

    def in_order(self) -> list[list[tuple[int, int]]]:
        """The lists in the order the marks are asked for."""
        return [self.far_l, self.near_l, self.far_r, self.near_r]

    @property
    def complete(self) -> bool:
        return all(len(marks) >= 2 for marks in self.in_order())

    def undo(self) -> bool:
        for marks in reversed(self.in_order()):
            if marks:
                marks.pop()
                return True
        return False

    def to_state(self) -> plane.ClickState:
        clicks = plane.ClickState()
        clicks.far_l = list(self.far_l[:2])
        clicks.far_r = list(self.far_r[:2])
        clicks.near_l = list(self.near_l[:2])
        clicks.near_r = list(self.near_r[:2])
        return clicks


@dataclass
class AlignFit:
    """What eight post marks work out to; `ok` is False when they contradict."""

    ok: bool
    note: str
    clicks: plane.ClickState
    snap_l: np.ndarray | None
    snap_r: np.ndarray | None
    size: tuple[int, int]
    focal: float
    angles: str
    found: int | None = None  # how many of the four posts the marks could be moved onto, if tried


@dataclass
class CallState:
    banner: str = ""
    detail: str = ""
    call: str = ""
    frame_i: int = 0
    frame_n: int = 0
    playing: bool = False
    speed: float = 1.0
    metrics: str = ""
    kept_path: str | None = None
    discarded: bool = False
    note: str = ""
    confidence: float = 0.0
    confidence_note: str = ""
    ortho_id: int = 0  # bumps per replay; UI fetches the scene once per id
    # The demo's known answer, shown because the clip itself couldn't be called
    example: bool = False
    clip_fps: float = 0.0


class WebSession:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._switch_lock = threading.Lock()
        self._switching = False

        self.mode: str = "demo"  # local | demo
        self.demo_name: str | None = None
        self.phase: str = "idle"  # idle | watching | align | armed | deciding | replay
        self.source_ready: bool = False
        self.source_message: str = "Pick a source to begin"
        self.aligned: bool = False
        self.fps: float = 0.0
        self.ae_on: bool = False
        self.detect_armed: bool = False
        self.toast: str = ""

        self._cap_l: cv2.VideoCapture | None = None
        self._cap_r: cv2.VideoCapture | None = None
        # Held to read or release the demo videos: doing both at once kills the process
        self._cap_lock = threading.Lock()
        self._frame_l: np.ndarray | None = None
        self._raw_pair: tuple[np.ndarray | None, np.ndarray | None] | None = None
        self._frame_r: np.ndarray | None = None
        self._jpeg_l: bytes = b""
        self._jpeg_r: bytes = b""
        self._orient = cam_orient.load_cam_orient()

        self.align = AlignClicks()
        self._align_fit: AlignFit | None = None  # once all eight marks are in
        self.plane_snap: dict | None = None
        self._last_specs: tuple | None = None
        self._load_plane()

        self.call = CallState()
        self._last_event: EventResult | None = None
        self._ortho_scene: dict[str, Any] | None = None
        self._ortho_id = 0
        self._replay_frames_l: list[np.ndarray] = []
        self._replay_frames_r: list[np.ndarray] = []
        self._replay_stop = threading.Event()

        self._board_detect = False
        self._charuco_cfg = None
        self.lens_pictures = LensPictures()
        self._lens_turn = 0
        self._before_practice: tuple[str, str | None, tuple | None] | None = None
        self._decide_thread: threading.Thread | None = None
        self._decide_lock = threading.Lock()  # one clip through the ball model at a time
        self._decide_progress: float | None = None
        self._keep_lock = threading.Lock()
        self._viewers = 0
        self._replay_accum = 0.0
        self._replay_clock: float | None = None  # when the replay last moved on
        self._last_frame_push = 0.0
        self._last_live_tick = 0.0
        self._capture_paused = False
        self._live_post_ov: dict[str, Any] = {"key": None, "l": None, "r": None}

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._listeners: list[Callable[[dict], None]] = []
        self._cams: CameraPair | None = None
        self._cams_seq = -1
        self._cam_list: list[dict[str, Any]] = []
        self._watch_id = 0  # changes when watching starts or stops; old clips are dropped
        self._clips: queue.Queue[tuple[int, Clip]] = queue.Queue(maxsize=MAX_WAITING_CLIPS)
        self._clip_thread: threading.Thread | None = None  # checks them, one by one
        self._checking = False  # a recorded clip is being looked at
        self._shot_waiting = False  # decided, waiting for the open call to be closed
        self._model = None
        self._model_mtime = 0.0
        self._model_lock = threading.Lock()

        self.referee = RefereeFeed()

        self._start_loop()

    # —— public state ——
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            step = None
            if self.phase == "align":
                cs = self._align_step()
                step = {
                    "index": cs.index,
                    "side": cs.side,
                    "point": cs.point,
                    "title": cs.title,
                    "detail": cs.detail,
                    "done": cs.done,
                    "post": cs.post,
                }
            return {
                "mode": self.mode,
                "demo": self.demo_name,
                "phase": self.phase,
                "source_ready": self.source_ready,
                "source_message": self.source_message,
                "switching": self._switching,
                "aligned": self.aligned,
                "posts_stale": self._posts_stale(),
                "model_ready": BALL_MODEL.is_file(),
                "decide_progress": self._decide_progress,
                "fps": round(self.fps, 1),
                "ae_on": self.ae_on,
                "detect_armed": self.detect_armed,
                "watch_status": self._watch_status(),
                "cameras": list(self._cams.specs) if self._cams is not None else None,
                # [left, right]: what to show in place of a camera's picture
                "camera_errors": (
                    list(self._cams.problems) if self._cams is not None else ["", ""]
                ),
                "orient": self._orient.label(),
                "orient_left": self._orient.left.label(),
                "orient_right": self._orient.right.label(),
                "align_step": step,
                "align_counts": self.align.counts(),
                "align_found": self._align_fit.found if self._align_fit is not None else None,
                "call": {
                    "banner": self.call.banner,
                    "detail": self.call.detail,
                    "call": self.call.call,
                    "frame_i": self.call.frame_i,
                    "frame_n": self.call.frame_n,
                    "playing": self.call.playing,
                    "speed": self.call.speed,
                    "metrics": self.call.metrics,
                    "kept_path": self.call.kept_path,
                    "discarded": self.call.discarded,
                    "can_keep": bool(
                        self._last_event
                        and self._last_event.frames_l
                        and not self.call.discarded
                    ),
                    "note": self.call.note,
                    "confidence": round(float(self.call.confidence or 0.0), 0),
                    "confidence_note": self.call.confidence_note or "",
                    "ortho_id": self.call.ortho_id,
                    "example": self.call.example,
                    "clip_fps": round(self.call.clip_fps, 1),
                },
                "board_detect": self._board_detect,
                "has_frames": self._frame_l is not None and self._frame_r is not None,
                "referee": self.referee.summary(),
            }

    def _align_step(self):
        c = self.align.counts()
        return ui_helpers.get_calib_step(
            c["far_l"], c["far_r"], False, False, c["near_l"], c["near_r"],
            plane_ready=self._align_fit is not None and self._align_fit.ok,
        )

    def _watch_status(self) -> str:
        if self._cams is None:
            return ""
        if self._shot_waiting and self.phase == "replay":
            return "Another shot is ready. Close this one to see it."
        status = self._cams.status()
        if self._checking and self.phase == "armed" and status.startswith("Watching"):
            return "Checking that clip, still watching"
        return status

    def ortho_scene(self) -> dict[str, Any] | None:
        with self._lock:
            return self._ortho_scene

    def subscribe(self, fn: Callable[[dict], None]) -> Callable[[], None]:
        with self._lock:
            self._listeners.append(fn)

        def _unsub() -> None:
            with self._lock:
                if fn in self._listeners:
                    self._listeners.remove(fn)

        return _unsub

    def add_viewer(self, n: int) -> None:
        """Someone started (+1) or stopped (-1) looking at the camera pictures."""
        with self._lock:
            self._viewers = max(0, self._viewers + n)
            if n > 0:
                self._last_live_tick = 0.0

    def _broadcast(self, msg: dict) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for fn in listeners:
            try:
                fn(msg)
            except Exception:  # noqa: BLE001
                pass

    def _referee_status(self) -> str:
        cams = self._cams
        if self.phase == "deciding":
            return "checking"
        if cams is None or not cams.armed:
            return "paused"
        if cams.problem:
            return "problem"
        return "checking" if self._checking else "watching"

    def _tell_referee(self, result: EventResult, *, practice: bool = False) -> None:
        # Not seen well enough to say: `call` is no_cross, but it isn't "still in play"
        unsure = result.banner.strip().upper() == "NO CALL"
        self.referee.publish(
            "no_call" if unsure else result.call.value,
            confidence=0.0 if unsure else result.confidence, practice=practice,
        )

    def _push_state(self) -> None:
        self.referee.set_status(self._referee_status())
        self._broadcast({"type": "state", "state": self.snapshot()})

    def get_jpegs(self) -> tuple[bytes, bytes]:
        with self._lock:
            return self._jpeg_l, self._jpeg_r

    # —— source switching ——
    def set_source(
        self,
        mode: str,
        demo: str | None = None,
        cameras: tuple[int | str | None, int | str | None] | None = None,
    ) -> dict[str, Any]:
        mode = (mode or "").strip().lower()
        if mode not in ("local", "demo"):
            raise ValueError("mode must be local or demo")
        if not self._switch_lock.acquire(blocking=False):
            raise SOURCE_BUSY
        try:
            self._switching = True
            self._push_state()
            LOG.action(f"Switching source → {mode}" + (f" / {demo}" if demo else ""))
            self._stop_captures()
            if self.practising_lens or demo == LENS_PRACTICE:
                self.lens_pictures.clear()  # pictures from different lenses don't mix
            self.lens_pictures.auto = False
            if mode == "local":
                use_clip_lenses(None)
            with self._lock:
                self.mode = mode
                self.demo_name = demo
                self.phase = "idle"
                self.detect_armed = False
                self.source_ready = False
                self.source_message = "Opening cameras…" if mode == "local" else "Opening demo…"
                self._decide_progress = None
                self._clear_call_locked()
            self._push_state()

            if mode == "demo":
                self._open_demo(demo)
            else:
                self._open_local(cameras)
            self._load_plane()

            with self._lock:
                self.source_ready = True
                self.phase = "watching"
                self.source_message = self._ready_message()
            LOG.info(self.source_message)
            self._push_state()
            return self.snapshot()
        except Exception as exc:
            with self._lock:
                self.source_ready = False
                self.source_message = str(exc)
                self.phase = "idle"
            LOG.error(str(exc), code=getattr(exc, "code", "SOURCE"))
            self._push_state()
            raise
        finally:
            self._switching = False
            self._switch_lock.release()
            self._push_state()

    def _ready_message(self) -> str:
        if self.mode == "demo":
            return f"Demo ready - {self.demo_name or 'first clip'}"
        if self._cams is not None and self._cams.problem:
            return self._cams.problem
        return "Cameras ready"

    def _stop_captures(self) -> None:
        self._replay_stop.set()
        self._capture_paused = True
        time.sleep(0.05)  # let the frame loop notice pause
        with self._lock:
            caps = (self._cap_l, self._cap_r)
            self._cap_l = self._cap_r = None
            cams = self._cams
            self._cams = None
            self._cams_seq = -1
            self._watch_id += 1
            self._frame_l = self._frame_r = self._raw_pair = None
            self._jpeg_l = self._jpeg_r = b""
        with self._cap_lock:
            for cap in caps:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:  # noqa: BLE001
                        pass
        if cams is not None:
            cams.close()

    def _rig(self) -> AppSettings:
        """The settings, with the goal the open demo was filmed on."""
        s = get_settings()
        demo = get_demo(self.demo_name) if self.mode == "demo" and self.demo_name else None
        if demo is None or not demo.gaa_goal:
            return s
        baseline, behind, _ = resolve_goal_rig(s, gaa_goal=True)
        return replace(s, gaa_goal=True, baseline_m=baseline, behind_m=behind)

    def _demo_is_rendered(self) -> bool:
        """A made pitch clip: plain enough to find the ball by movement alone."""
        demo = get_demo(self.demo_name) if self.mode == "demo" and self.demo_name else None
        return demo is not None and demo.gaa_goal

    def _open_demo(self, name: str | None) -> None:
        demo = get_demo(name)
        if demo is None:
            raise demo_missing(name or "")
        cap_l = cv2.VideoCapture(str(demo.left))
        cap_r = cv2.VideoCapture(str(demo.right))
        if not cap_l.isOpened() or not cap_r.isOpened():
            cap_l.release()
            cap_r.release()
            raise demo_missing(demo.name)
        # Prefer clip meta orient when present
        meta = demo.path / "meta.json"
        # The indoor clips came from this rig's cameras; made ones have lenses of their own
        use_clip_lenses(LensStore() if demo.gaa_goal or demo.name == LENS_PRACTICE else None)
        orient = cam_orient.orient_from_clip_meta(meta)
        if orient is not None:
            self._orient = orient
        else:
            self._orient = cam_orient.load_cam_orient(reload=True)
        self._cap_l, self._cap_r = cap_l, cap_r
        self.demo_name = demo.name
        self._capture_paused = False
        LOG.info(f"Opened demo {demo.label()}")

    def _open_local(
        self, cameras: tuple[int | str | None, int | str | None] | None = None,
    ) -> None:
        try:
            left, right, dead = (*cameras, None) if cameras else find_cameras()
            if left is not None and left == right:
                raise RuntimeError("Pick a different camera for each side.")
            cams = CameraPair(
                left, right, get_settings(), dead=dead,
                on_clip=self._on_clip, on_status=self._push_state,
            )
        except RuntimeError as exc:
            raise cam_open_failed(str(exc)) from exc
        if left is not None and right is not None and dead is None:
            plane.save_cameras(left, right)
        self._cams = cams
        self._orient = cam_orient.load_cam_orient(reload=True)
        self._capture_paused = False
        if cams.problems != ["", ""]:
            LOG.warn(" ".join(p for p in cams.problems if p))
        LOG.info(f"Opened cameras: left {left}, right {right}")
        specs = (left, right)
        if cameras and self._last_specs is not None and specs != self._last_specs:
            self._check_marks_fit(specs)
        self._last_specs = specs

    def list_cameras(self) -> list[dict[str, Any]]:
        """Cameras the operator can pick from: [{id, name}]."""
        named = plane.named_cameras()
        if named:
            return [{"id": c["index"], "name": c["name"]} for c in named]
        # No names on this system: cameras must be tried one by one, which only
        # works while we aren't using them ourselves.
        if self._cams is None and not self._switching:
            self._cam_list = [
                {"id": i, "name": f"Camera {i} ({size})"} for i, size in plane.list_cameras()
            ]
        return self._cam_list

    # —— frame loop ——
    def _start_loop(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="scorejury-web-frames", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        self._replay_stop.set()
        self.referee.stop(remember=False)
        self._stop_captures()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        last_t = time.time()
        frames = 0
        while not self._stop.is_set():
            try:
                if self.phase == "replay" and self._replay_frames_l:
                    self._tick_replay()
                else:
                    self._tick_live()
                frames += 1
                now = time.time()
                if now - last_t >= 1.0:
                    cams = self._cams
                    # With cameras on, show how fast they really deliver
                    self.fps = cams.fps() if cams is not None else frames / (now - last_t)
                    frames = 0
                    last_t = now
                    self._push_state()
            except Exception as exc:  # noqa: BLE001
                LOG.error(f"Frame loop: {exc}")
                time.sleep(0.1)
            time.sleep(0.001)

    def _tick_live(self) -> None:
        if self._capture_paused or self.phase == "deciding":
            time.sleep(0.03)
            return
        # The browser gets ~18 pictures a second; preparing more is wasted work
        # that the recorder could use
        gap = LIVE_VIEW_GAP_S if self._viewers else IDLE_VIEW_GAP_S
        rest = self._last_live_tick + gap - time.perf_counter()
        if rest > 0:
            time.sleep(min(rest, LIVE_VIEW_GAP_S))  # short naps: a viewer may arrive
            if rest > LIVE_VIEW_GAP_S:
                return
        self._last_live_tick = time.perf_counter()
        fl = fr = None
        missing = (False, False)
        with self._lock:
            cams = self._cams
            cap_l, cap_r = self._cap_l, self._cap_r
            orient = self._orient
            mode = self.mode
        if cams is not None:
            pair = cams.latest()
            if pair is not None and pair[0] != self._cams_seq:
                self._cams_seq = pair[0]
                missing = (pair[1] is None, pair[2] is None)
                if not missing[0]:
                    fl = cam_orient.orient_side(pair[1], "left", orient)
                if not missing[1]:
                    fr = cam_orient.orient_side(pair[2], "right", orient)
                # A black stand-in keeps the steps below simple; it is never shown
                fl = np.zeros_like(fr) if missing[0] else fl
                fr = np.zeros_like(fl) if missing[1] else fr
        elif cap_l is not None and cap_r is not None:
            with self._cap_lock:
                if cap_l is not self._cap_l or cap_r is not self._cap_r:
                    return  # closed or switched meanwhile
                ok_l, raw_l = cap_l.read()
                ok_r, raw_r = cap_r.read()
                if mode == "demo":
                    if not ok_l or raw_l is None:
                        cap_l.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok_l, raw_l = cap_l.read()
                    if not ok_r or raw_r is None:
                        cap_r.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok_r, raw_r = cap_r.read()
            if ok_l and ok_r and raw_l is not None and raw_r is not None:
                fl = cam_orient.orient_side(raw_l, "left", orient)
                fr = cam_orient.orient_side(raw_r, "right", orient)

        if fl is None or fr is None:
            time.sleep(0.005 if cams is not None else 0.02)
            return
        raw = (fl, fr)
        fl, fr = undistort_pair(fl, fr)
        if fl is raw[0] or fr is raw[1]:
            raw = (raw[0].copy(), raw[1].copy())  # overlays below draw in place
        if self.lens_pictures.auto:
            self._lens_turn ^= 1  # one side a tick: finding the board takes a while
            if not missing[self._lens_turn]:
                self.lens_pictures.watch(("left", "right")[self._lens_turn], raw[self._lens_turn])

        # Optional ChArUco overlay
        if self._board_detect:
            try:
                from scorejury.charuco_board import BoardConfig, detect_board
                cfg = self._charuco_cfg or BoardConfig()
                det_l = detect_board(fl, cfg, draw=True)
                det_r = detect_board(fr, cfg, draw=True)
                if det_l.overlay_bgr is not None:
                    fl = det_l.overlay_bgr
                if det_r.overlay_bgr is not None:
                    fr = det_r.overlay_bgr
            except Exception:  # noqa: BLE001
                pass

        # Subtle yellow posts on live / demo (not during Align clicks)
        if self.phase != "align" and bool(get_settings().show_plane):
            try:
                self._stamp_live_posts(fl, fr)
            except Exception:  # noqa: BLE001
                pass

        if self.phase == "align":
            try:
                step = self._align_step()
                # Yellow post rays + click marks (same as Qt Align). The page says
                # what to tap next, so nothing else goes over the picture.
                clicks = self.align.to_state()
                clicks.mode = step.post if step.post in ("far", "near") else "far"
                clicks.draw_on(fl, fr)
            except Exception:  # noqa: BLE001
                pass

        jl = b"" if missing[0] else _jpeg(fl)
        jr = b"" if missing[1] else _jpeg(fr)
        with self._lock:
            self._frame_l = None if missing[0] else fl
            self._frame_r = None if missing[1] else fr
            self._raw_pair = (None if missing[0] else raw[0], None if missing[1] else raw[1])
            self._jpeg_l, self._jpeg_r = jl, jr
        self._push_frames()

    def _push_frames(self) -> None:
        """Throttle WS frame events (~18 fps) so the UI stays smooth."""
        now = time.time()
        if now - self._last_frame_push < 0.055:
            return
        self._last_frame_push = now
        self._broadcast({"type": "frames", "left": True, "right": True, "ts": now})

    def _publish_replay_frame(self, *, force: bool = False) -> int:
        """Encode + push the current replay frame. Returns frame index."""
        with self._lock:
            n = len(self._replay_frames_l)
            if n == 0:
                return 0
            i = max(0, min(n - 1, int(self.call.frame_i)))
            self.call.frame_i = i
            self.call.frame_n = n
            fl = self._replay_frames_l[i]
            fr = self._replay_frames_r[i] if i < len(self._replay_frames_r) else fl
        jl, jr = _jpeg(fl), _jpeg(fr)
        with self._lock:
            self._jpeg_l, self._jpeg_r = jl, jr
            self._frame_l, self._frame_r = fl, fr
        if force:
            self._last_frame_push = 0.0
        self._push_frames()
        return i

    def _replay_pace(self) -> float:
        """Playing speed right now. 0 is automatic: quick, then slow through the crossing."""
        if self.call.speed:
            return max(0.125, float(self.call.speed))
        mark = getattr(self._last_event, "mark_frame_i", None)
        if mark is None:
            return 0.5
        # Seconds before (or after) the line, at the speed it happened
        away = (int(self.call.frame_i) - int(mark)) / (self.call.clip_fps or TUNED_FPS)
        return AUTO_SLOW if -0.15 <= away <= 0.08 else 0.5 if -0.6 <= away <= 0.3 else 1.0

    def _tick_replay(self) -> None:
        now = time.perf_counter()
        with self._lock:
            n = len(self._replay_frames_l)
            if n == 0:
                return
            prev_i = int(self.call.frame_i)
            speed = self._replay_pace()
            if not self.call.playing:
                self._replay_clock = None
            else:
                # By the clock, so 1× is the speed it really happened however long
                # drawing a frame takes. Fractions add up for ½ / ¼.
                if self._replay_clock is not None:
                    passed = min(now - self._replay_clock, 0.25)
                    self._replay_accum += speed * (self.call.clip_fps or TUNED_FPS) * passed
                self._replay_clock = now
                step = int(self._replay_accum)
                if step >= 1:
                    self._replay_accum -= step
                    self.call.frame_i = min(n - 1, self.call.frame_i + step)
                    if self.call.frame_i >= n - 1:
                        self.call.playing = False
                        self._replay_accum = 0.0
            i = max(0, min(n - 1, self.call.frame_i))
            if i != prev_i:
                self.call.metrics = self._metrics_for_frame(self._last_event, i)
        if i != prev_i:
            self._publish_replay_frame(force=True)
            self._push_state()
        time.sleep(max(0.0, REPLAY_TICK_S - (time.perf_counter() - now)))

    # —— actions ——
    def action(self, name: str, payload: dict | None = None) -> dict[str, Any]:
        payload = payload or {}
        name = (name or "").strip().lower()
        handlers = {
            "arm": self.arm,
            "disarm": self.disarm,
            "align_start": self.align_start,
            "align_click": lambda: self.align_click(payload),
            "align_save": self.align_save,
            "align_reset": self.align_reset,
            "align_undo": self.align_undo,
            "orient_cycle": lambda: self.orient_cycle(str(payload.get("side", "left"))),
            "keep_replay": lambda: self.keep_replay(payload),
            "discard_replay": self.discard_replay,
            "replay_play": lambda: self.replay_control("play"),
            "replay_pause": lambda: self.replay_control("pause"),
            "replay_toggle": lambda: self.replay_control("toggle"),
            "replay_step": lambda: self.replay_control("step", payload.get("delta", 1)),
            "replay_seek": lambda: self.replay_control("seek", payload.get("frame")),
            "replay_speed": lambda: self.replay_control("speed", payload.get("speed")),
            "close_call": self.close_call,
            "demo_next": self.demo_next,
            "demo_prev": self.demo_prev,
            "demo_rerun": self.demo_rerun,
            "board_detect_on": lambda: self.set_board_detect(True),
            "board_detect_off": lambda: self.set_board_detect(False),
            "home": self.home,
        }
        fn = handlers.get(name)
        if fn is None:
            raise ValueError(f"Unknown action: {name}")
        return fn()

    def home(self) -> dict[str, Any]:
        """Close whatever is open and stop watching."""
        self.close_call()
        return self.disarm() if self.detect_armed else self.snapshot()

    def arm(self) -> dict[str, Any]:
        if not self.source_ready:
            raise ValueError("Turn on the cameras or open a demo first")
        if self.phase == "deciding":
            return self.snapshot()
        if self.practising_lens:
            raise ValueError("These are the lens practice clips. Open a demo or the cameras first")
        if self.mode == "demo":
            return self._start_demo_decide()
        if not self.aligned and self.plane_snap is None:
            LOG.warn("Posts not marked, so calls can't be made", code="PLANE_MISSING")
        with self._lock:
            self._set_watching_locked(True)
        # Load the ball model now so the first shot isn't slow
        threading.Thread(target=self._ball_model, daemon=True).start()
        LOG.action("Watching for shots")
        self._push_state()
        return self.snapshot()

    def disarm(self) -> dict[str, Any]:
        with self._lock:
            self._set_watching_locked(False)
        LOG.action("Stopped watching")
        self._push_state()
        return self.snapshot()

    def _set_watching_locked(self, on: bool) -> None:
        """Start or stop looking for shots on the USB cameras."""
        self._watch_id += 1
        self._shot_waiting = False
        self.detect_armed = bool(on)
        if on:
            self.phase = "armed"
        elif self.phase == "armed":
            self.phase = "watching"
        if self._cams is not None:
            self._cams.arm(on)

    def _on_clip(self, clip: Clip) -> None:
        """A clip was recorded (camera thread). Watching carries on meanwhile."""
        LOG.info(f"Recorded {len(clip.frames_l)} frames at {clip.fps:.0f} fps, checking")
        try:
            self._clips.put_nowait((self._watch_id, clip))
        except queue.Full:
            LOG.warn("Too many clips waiting, skipped one", hint="Close the open call")
            return
        with self._lock:
            if self._clip_thread is None or not self._clip_thread.is_alive():
                self._clip_thread = threading.Thread(
                    target=self._decide_clips, name="scorejury-decide", daemon=True,
                )
                self._clip_thread.start()

    def _decide_clips(self) -> None:
        while not self._stop.is_set():
            watch_id, clip = self._clips.get()
            if watch_id != self._watch_id:
                continue
            self._checking = True
            self._push_state()
            try:
                self._decide_clip(watch_id, clip)
            except Exception as exc:  # noqa: BLE001
                LOG.error(f"Could not check that clip: {exc}")
            finally:
                self._checking = False
                self._push_state()

    def _decide_clip(self, watch_id: int, clip: Clip) -> None:
        started = time.perf_counter()
        result = self._try_real_decide(
            _UprightFrames(clip.frames_l, "left", self._orient),
            _UprightFrames(clip.frames_r, "right", self._orient),
            fps=clip.fps, times=(clip.times_l, clip.times_r), job=watch_id,
        )
        LOG.info(f"Checked in {time.perf_counter() - started:.1f} s")
        if watch_id != self._watch_id:
            return  # stopped or switched source meanwhile
        if result is None or not should_open_instant_replay(result):
            LOG.info("No shot in that clip, still watching")
            return
        # Before the replay opens, which may have to wait for an earlier one to be closed
        self._tell_referee(result)
        # Write the video while the replay opens; it keeps its own list of pictures
        threading.Thread(
            target=self._save_event, args=(replace(result), clip.fps),
            name="scorejury-save", daemon=True,
        ).start()
        while self.phase == "replay" and watch_id == self._watch_id:
            if not self._shot_waiting:
                self._shot_waiting = True
                self._push_state()
            time.sleep(0.1)
        self._shot_waiting = False
        if watch_id == self._watch_id and self.phase == "armed":
            self._enter_replay(result, detail=ui_helpers.explain_call(result.banner).meaning)

    @staticmethod
    def _save_event(result: EventResult, fps: float) -> None:
        try:
            save_event(result, fps)
        except Exception as exc:  # noqa: BLE001
            LOG.warn(f"Auto-save event failed: {exc}")

    def _ball_model(self):
        """
        The YOLO ball model, or None when it isn't installed. Loaded once, and
        again when the Train tab has written a better one.
        """
        with self._model_lock:
            try:
                mtime = BALL_MODEL.stat().st_mtime
            except OSError:
                return self._model
            if self._model is None or mtime != self._model_mtime:
                self._model, _ = plane.load_ball_model(str(BALL_MODEL))
                self._model_mtime = mtime
            return self._model

    def _start_demo_decide(self) -> dict[str, Any]:
        """Kick off demo decide on a worker thread so the UI stays responsive."""
        demo = get_demo(self.demo_name)
        if demo is None:
            raise demo_missing(self.demo_name or "")
        # Freeze the preview: the clip is read once, from the start, for the call
        self._stop_captures()
        with self._lock:
            job = self._watch_id
            self.phase = "deciding"
            self.detect_armed = True
            self._decide_progress = 0.0
            self._clear_call_locked()
        self._push_state()
        LOG.action(f"Running demo — {demo.name}", hint="Deciding in background…")

        def _worker() -> None:
            try:
                self._run_demo_decide_body(demo, job)
            except Exception as exc:  # noqa: BLE001
                LOG.error(f"Demo decide failed: {exc}", hint="Try another demo or check samples/")
                with self._lock:
                    if job != self._watch_id:
                        return
                    self.phase = "watching" if self.source_ready else "idle"
                    self.detect_armed = False
                self._reopen_demo(job)
            finally:
                if job == self._watch_id:
                    self._decide_progress = None
                self._push_state()

        self._decide_thread = threading.Thread(
            target=_worker, name="scorejury-demo-decide", daemon=True,
        )
        self._decide_thread.start()
        return self.snapshot()

    def _reopen_demo(self, job: int) -> None:
        """Bring the demo's moving preview back, unless something newer started."""
        if job != self._watch_id or self.mode != "demo":
            return
        try:
            self._open_demo(self.demo_name)
        except Exception as exc:  # noqa: BLE001
            LOG.warn(f"Could not resume demo preview: {exc}")
            self._capture_paused = False

    def _run_demo_decide_body(self, demo: DemoClip, job: int) -> None:
        """
        Load demo frames, run YOLO decide when possible, open replay with overlays.
        `job` stops matching once the operator cancels or opens something else.
        """
        frames_l: list[np.ndarray] = []
        frames_r: list[np.ndarray] = []
        cap_l = cv2.VideoCapture(str(demo.left))
        cap_r = cv2.VideoCapture(str(demo.right))
        clip_fps = float(np.clip(cap_l.get(cv2.CAP_PROP_FPS) or 15.0, 5.0, 120.0))
        try:
            while job == self._watch_id and len(frames_l) < MAX_DEMO_FRAMES:
                ok_l, raw_l = cap_l.read()
                ok_r, raw_r = cap_r.read()
                if not ok_l or not ok_r or raw_l is None or raw_r is None:
                    break
                fl = cam_orient.orient_side(raw_l, "left", self._orient)
                fr = cam_orient.orient_side(raw_r, "right", self._orient)
                if not demo.gaa_goal:  # a made clip has no lens to straighten
                    fl, fr = undistort_pair(fl, fr)
                frames_l.append(fl)
                frames_r.append(fr)
        finally:
            cap_l.release()
            cap_r.release()

        if job != self._watch_id:
            return
        if not frames_l:
            raise demo_missing(demo.name)

        call = (demo.call or "goal").lower()
        if call in ("no_goal",):
            call = "no_cross"
        banner = {
            "goal": "POINT",
            "wide": "WIDE",
            "post": "OFF THE POST",
            "no_cross": "STILL IN PLAY",
        }.get(call, call.upper())

        result: EventResult | None = None
        try:
            result = self._try_real_decide(frames_l, frames_r, fps=clip_fps, job=job)
        except Exception as exc:  # noqa: BLE001
            LOG.warn(f"Quality decide failed: {exc}", hint="Using expected demo call")
        if job != self._watch_id:
            return

        example = result is None or (int(result.n_stereo or 0) < 1 and result.crossing_xyz is None)
        if result is None:
            ec = EventCall.GOAL
            for member in EventCall:
                if member.value == call or member.name.lower() == call:
                    ec = member
                    break
            result = EventResult(
                call=ec,
                banner=banner,
                n_frames=len(frames_l),
                frames_l=frames_l,
                frames_r=frames_r,
                frames_l_clean=list(frames_l),
                frames_r_clean=list(frames_r),
                message=f"Demo expected · {banner}",
                clip_fps=clip_fps,
            )
            LOG.warn(
                "Showing the demo's known answer: the clip wasn't checked",
                hint="Label frames in Train, or copy in models/football_yolov8n.pt",
            )
        else:
            # Prefer model call; keep expected banner only if model had no stereo
            if example:
                result.banner = banner
                result.call = next(
                    (m for m in EventCall if m.value == call),
                    result.call,
                )
                result.confidence = 0.0
                result.confidence_note = ""
                LOG.warn("Showing the demo's known answer: the ball wasn't seen in 3D")
            result.frames_l_clean = list(frames_l)
            result.frames_r_clean = list(frames_r)
            result.frames_l = frames_l
            result.frames_r = frames_r
            result.clip_fps = result.clip_fps or clip_fps

        detail = ui_helpers.explain_call(result.banner).meaning
        self._tell_referee(result, practice=True)
        if not example:  # a call nobody made doesn't belong among the events
            threading.Thread(
                target=self._save_event, args=(replace(result), result.clip_fps),
                name="scorejury-save", daemon=True,
            ).start()
        self._enter_replay(result, detail=detail, example=example, job=job)
        self._reopen_demo(job)

    def _try_real_decide(
        self,
        frames_l: list[np.ndarray],
        frames_r: list[np.ndarray],
        *,
        fps: float = 15.0,
        times: tuple[list[float], list[float]] | None = None,
        job: int | None = None,
    ) -> EventResult | None:
        """The Call for a clip. None without a ball model, or once `job` is stale."""
        with self._decide_lock:
            if job is not None and job != self._watch_id:
                return None
            apply_settings(self._rig())  # the post thickness is read from there
            try:
                return self._decide_locked(frames_l, frames_r, fps=fps, times=times, job=job)
            finally:
                apply_settings(get_settings())

    def _decide_locked(
        self,
        frames_l: Sequence[np.ndarray],
        frames_r: Sequence[np.ndarray],
        *,
        fps: float,
        times: tuple[list[float], list[float]] | None,
        job: int | None,
    ) -> EventResult | None:
        model = self._ball_model()
        finder = None
        if model is None:
            if not self._demo_is_rendered():
                return None
            LOG.info("No ball model, so the ball is found by its movement in this clip")
            finder = MotionFinder(frames_l, frames_r, fps)
        from scorejury.event_pipeline import (
            decide_from_dets,
            sync_right_to_left,
            track_clip_quality,
        )
        from scorejury.event_pipeline import _build_trail_uvs as build_trail_uvs

        s = self._rig()
        h, w = frames_l[0].shape[:2]
        data = self.plane_snap if isinstance(self.plane_snap, dict) else {}
        # Mouth / cam spacing = settings only (never plane.json / click span)
        baseline = float(s.baseline_m)
        clicks = plane.ClickState()
        clicks.load_dict(data.get("clicks") or {})
        if not clicks.both_posts_ready():
            clicks.far_l = list(self.align.far_l[:2])
            clicks.far_r = list(self.align.far_r[:2])
            clicks.near_l = list(self.align.near_l[:2])
            clicks.near_r = list(self.align.near_r[:2])
        P1, P2, pos_l, pos_r = rig_cameras(data, clicks, s, (w, h))

        def progress(i: int, n: int) -> bool:
            if job is not None and job != self._watch_id:
                return False
            done = round(i / max(n, 1), 2)
            if self.phase == "deciding" and done != self._decide_progress:
                self._decide_progress = done
                self._push_state()
            return True

        dets, _stats = track_clip_quality(
            frames_l,
            frames_r,
            model=model,
            imgsz=s.imgsz,
            conf=s.yolo_conf,
            P1=P1,
            P2=P2,
            pos_l=pos_l,
            pos_r=pos_r,
            require_stereo=False,
            fps=fps,
            on_progress=progress,
            finder=finder,
        )
        if not dets or (job is not None and job != self._watch_id):
            return None
        if times is not None:  # from the cameras: drop the still lead-in and tail
            part = _around_the_ball(dets, fps)
            dets, frames_l, frames_r = dets[part], frames_l[part], frames_r[part]
            times = (times[0][part], times[1][part])

        if self.plane_snap is not None or self.aligned:
            result = decide_from_dets(
                sync_right_to_left(dets, *times) if times else dets,
                P1, P2, pos_l, pos_r, baseline,
                align_clicks=clicks, fps=fps, wh=(w, h),
            )
        else:
            # Boxes + 2D trail without a plane (no 3D call)
            hits = sum(
                1
                for fd in dets
                if getattr(fd, "det_l", None) is not None or getattr(fd, "det_r", None) is not None
            )
            result = EventResult(
                call=EventCall.NO_CROSS,
                banner="STILL IN PLAY",
                n_frames=len(dets),
                n_stereo=0,
                dets=list(dets),
                frame_uv_l=build_trail_uvs(dets, side="l"),
                frame_uv_r=build_trail_uvs(dets, side="r"),
                message=f"Tracked ball ({hits} hits) — Align for 3D call",
            )
        # Overlays are painted on copies, so these can be the same pictures
        result.frames_l = result.frames_l_clean = list(frames_l)
        result.frames_r = result.frames_r_clean = list(frames_r)
        result.clip_fps = fps
        result.dets = list(dets)
        return result

    def _stamp_live_posts(self, fl: np.ndarray, fr: np.ndarray) -> None:
        """Draw muted yellow uprights onto live frames (in place)."""
        if not (self.aligned or self.plane_snap):
            return
        kw = self._replay_plane_kwargs([fl], [fr])
        if not kw:
            return
        from scorejury.app_common import pin_from_clicks

        hl, wl = fl.shape[:2]
        hr, wr = fr.shape[:2]
        clicks = kw["clicks"]
        baseline = float(kw["baseline"])
        extend_up = float(kw["extend_up"])
        half = baseline / 2.0
        key = (
            hl, wl, hr, wr,
            round(baseline, 4),
            len(clicks.far_l), len(clicks.near_l),
            len(clicks.far_r), len(clicks.near_r),
            id(kw.get("snap_l")), id(kw.get("snap_r")),
        )
        cache = self._live_post_ov
        if cache.get("key") != key or cache.get("l") is None or cache.get("r") is None:
            Po1, Po2 = kw["Po1"], kw["Po2"]
            pos_ol, pos_or = kw["pos_ol"], kw["pos_or"]
            sn_l, sn_r = kw.get("snap_l"), kw.get("snap_r")
            vp_l = plane.resolve_post_vp(Po1, clicks.far_l, clicks.near_l)
            vp_r = plane.resolve_post_vp(Po2, clicks.far_r, clicks.near_r)
            pin_l = pin2_l = pin_r = pin2_r = None
            pin_xl = pin2_xl = pin_xr = pin2_xr = None
            if len(clicks.far_l) >= 2:
                pin_l, pin_xl = pin_from_clicks(
                    Po1, clicks.far_l, baseline, extend_up, +half,
                )
            if len(clicks.near_l) >= 2:
                pin2_l, pin2_xl = pin_from_clicks(
                    Po1, clicks.near_l, baseline, extend_up, -half,
                )
            if len(clicks.far_r) >= 2:
                pin_r, pin_xr = pin_from_clicks(
                    Po2, clicks.far_r, baseline, extend_up, -half,
                )
            if len(clicks.near_r) >= 2:
                pin2_r, pin2_xr = pin_from_clicks(
                    Po2, clicks.near_r, baseline, extend_up, +half,
                )
            cache["l"] = plane.build_plane_overlay(
                (hl, wl), Po1, baseline, extend_up,
                pos_ol, pos_or, "L", affine=sn_l,
                posts_only=True, compact=True,
                pin_uv=pin_l, pin_post_x=pin_xl, pin_vp=vp_l,
                pin2_uv=pin2_l, pin2_post_x=pin2_xl,
            )
            cache["r"] = plane.build_plane_overlay(
                (hr, wr), Po2, baseline, extend_up,
                pos_ol, pos_or, "R", affine=sn_r,
                posts_only=True, compact=True,
                pin_uv=pin_r, pin_post_x=pin_xr, pin_vp=vp_r,
                pin2_uv=pin2_r, pin2_post_x=pin2_xr,
            )
            cache["key"] = key

        # Soft blend — live posts stay subtle vs bright Align / replay yellow
        alpha = 0.38
        for frame, ov in ((fl, cache["l"]), (fr, cache["r"])):
            if ov is None or ov.shape[:2] != frame.shape[:2]:
                continue
            mask = ov.any(axis=2)
            if not mask.any():
                continue
            base = frame[mask].astype(np.float32)
            over = ov[mask].astype(np.float32)
            frame[mask] = np.clip(
                base * (1.0 - alpha) + over * alpha, 0, 255,
            ).astype(np.uint8)

    def _replay_plane_kwargs(
        self,
        frames_l: list[np.ndarray],
        frames_r: list[np.ndarray],
    ) -> dict[str, Any] | None:
        """Build stamp_replay_planes args from the saved Align plane, or None."""
        data = self.plane_snap
        if not data or not frames_l or not frames_r:
            return None
        try:
            from scorejury import stereo_config as scfg
            from scorejury.stereo_calibrate import make_proj_for_side

            s = self._rig()
            hl, wl = frames_l[0].shape[:2]
            hr, wr = frames_r[0].shape[:2]
            baseline = float(s.baseline_m)
            extend_up = float(data.get("extend_up_m", 3.0))
            h_left = float(data.get("h_left_deg", data.get("h_angle_deg", s.h_angle_deg)))
            h_right = float(data.get("h_right_deg", -abs(s.h_angle_deg)))
            v_angle = float(data.get("v_angle_deg", s.v_angle_deg))
            focal = float(data.get("focal_px", scfg.FOCAL_FX_SPEC))

            pos_ol = np.array([-baseline / 2.0, 0.0, 0.0], dtype=np.float64)
            pos_or = np.array([baseline / 2.0, 0.0, 0.0], dtype=np.float64)
            # Overlay cams at behind=0 (same as Align / Qt replay)
            Po1 = make_proj_for_side("left", pos_ol, h_left, v_angle, focal, wl, hl)
            Po2 = make_proj_for_side("right", pos_or, h_right, v_angle, focal, wr, hr)

            clicks = plane.ClickState()
            clicks.load_dict(data.get("clicks") or {})
            # Fall back to in-session Align clicks if plane.json has none
            if not clicks.both_posts_ready():
                clicks.far_l = list(self.align.far_l[:2])
                clicks.far_r = list(self.align.far_r[:2])
                clicks.near_l = list(self.align.near_l[:2])
                clicks.near_r = list(self.align.near_r[:2])
            if not clicks.both_posts_ready():
                return None

            snap_l = data.get("overlay_snap_left")
            snap_r = data.get("overlay_snap_right")
            snap_l_arr = None if snap_l is None else np.asarray(snap_l, dtype=np.float64)
            snap_r_arr = None if snap_r is None else np.asarray(snap_r, dtype=np.float64)

            aw = int(data.get("image_width") or wl)
            ah = int(data.get("image_height") or hl)
            return {
                "Po1": Po1,
                "Po2": Po2,
                "pos_ol": pos_ol,
                "pos_or": pos_or,
                "baseline": baseline,
                "extend_up": extend_up,
                "snap_l": snap_l_arr,
                "snap_r": snap_r_arr,
                "clicks": clicks,
                "align_wh": (aw, ah),
            }
        except Exception as exc:  # noqa: BLE001
            LOG.warn(f"Replay plane args failed: {exc}")
            return None

    def _enter_replay(
        self,
        result: EventResult,
        *,
        detail: str = "",
        example: bool = False,
        job: int | None = None,
    ) -> None:
        # Bake goal plane + yellow box + trail onto display frames
        try:
            from scorejury.app_common import bake_replay_overlays

            src_l = list(
                getattr(result, "frames_l_clean", None) or result.frames_l or []
            )
            src_r = list(
                getattr(result, "frames_r_clean", None) or result.frames_r or []
            )
            plane_kw = self._replay_plane_kwargs(src_l, src_r)
            painted_l, painted_r = bake_replay_overlays(
                result, copy_frames=True, plane_kwargs=plane_kw,
            )
            if painted_l and painted_r:
                result.frames_l = painted_l
                result.frames_r = painted_r
            elif plane_kw is None and not self.aligned:
                LOG.warn(
                    "Replay without goal plane",
                    hint="Align + Save plane so posts show in Call",
                )
        except Exception as exc:  # noqa: BLE001
            LOG.warn(f"Replay overlay bake skipped: {exc}")

        s = self._rig()
        scene = build_scene(result, baseline_m=s.baseline_m, gaa=s.gaa_goal)
        metrics0 = self._metrics_for_frame(result, 0)
        conf = float(getattr(result, "confidence", 0.0) or 0.0)
        conf_note = str(getattr(result, "confidence_note", "") or "")
        with self._lock:
            if job is not None and job != self._watch_id:
                return  # cancelled while the overlays were being painted
            self._last_event = result
            self._ortho_scene = scene
            self._ortho_id += 1
            self._replay_frames_l = list(result.frames_l)
            self._replay_frames_r = list(result.frames_r)
            self.phase = "replay"
            self.detect_armed = False
            self.call = CallState(
                banner=result.banner,
                detail=detail or result.message,
                call=getattr(result.call, "value", str(result.call)),
                frame_i=0,
                frame_n=len(result.frames_l),
                playing=True,
                speed=0.0,  # automatic
                metrics=metrics0
                or ui_helpers.format_crossing_summary(
                    result.crossing_xyz,
                    float(getattr(result, "call_baseline_m", 0.0) or s.baseline_m),
                    call_banner=result.banner,
                    call_x_m=getattr(result, "call_x_m", None),
                    from_2d_bar=bool(getattr(result, "from_2d_bar", False)),
                ),
                confidence=conf,
                confidence_note=conf_note,
                ortho_id=self._ortho_id,
                example=example,
                clip_fps=float(result.clip_fps or 0.0),
            )
            self._replay_accum = 0.0
            self._replay_clock = None
        self._replay_stop.clear()
        self._publish_replay_frame(force=True)
        conf_txt = f" · {conf:.0f}%" if conf > 0 else ""
        LOG.info(f"Call — {result.banner}{conf_txt}", detail=detail or conf_note)
        self._push_state()

    def _metrics_for_frame(self, result: EventResult | None, frame_i: int) -> str:
        if result is None:
            return ""
        s = self._rig()
        call_base = float(getattr(result, "call_baseline_m", 0.0) or 0.0) or float(
            s.baseline_m
        )
        from_2d = bool(getattr(result, "from_2d_bar", False))
        call_x = getattr(result, "call_x_m", None)
        xyz = None
        if result.frame_xyz and 0 <= frame_i < len(result.frame_xyz):
            xyz = result.frame_xyz[frame_i]
        xyz_world = None
        world_list = getattr(result, "frame_xyz_world", None) or []
        if world_list and 0 <= frame_i < len(world_list):
            xyz_world = world_list[frame_i]
        # Prefer per-frame 3D when available (plane-frame XYZ + world for range)
        if xyz is not None:
            try:
                from scorejury.stereo_config import camera_positions

                pos_l_t, pos_r_t = camera_positions(s.baseline_m, s.behind_m)
                return ui_helpers.format_frame_metrics(
                    xyz,
                    np.asarray(pos_l_t, dtype=np.float64),
                    np.asarray(pos_r_t, dtype=np.float64),
                    frame_i=frame_i,
                    frame_n=result.n_frames or len(result.frames_l),
                    crossing_xyz=result.crossing_xyz,
                    baseline_m=call_base,
                    call_banner=result.banner,
                    xyz_world=xyz_world,
                    from_2d_bar=from_2d,
                    call_x_m=call_x,
                )
            except Exception:  # noqa: BLE001
                pass
        # Fall back to image UV from trail / det
        uv = None
        if result.frame_uv_l and 0 <= frame_i < len(result.frame_uv_l):
            uv = result.frame_uv_l[frame_i]
        if uv is None and result.frame_uv_r and 0 <= frame_i < len(result.frame_uv_r):
            uv = result.frame_uv_r[frame_i]
        lines = [
            ui_helpers.format_crossing_summary(
                result.crossing_xyz,
                call_base,
                call_banner=result.banner,
                call_x_m=call_x,
                from_2d_bar=from_2d,
            )
        ]
        if uv is not None:
            lines.append(f"Image  u {uv[0]:.0f}  v {uv[1]:.0f}")
        else:
            lines.append("No ball this frame")
        if xyz is None:
            lines.append("No 3D this frame (need both cameras)")
        return "\n".join(lines)

    def _clear_call_locked(self) -> None:
        self.call = CallState()
        self._last_event = None
        self._ortho_scene = None
        self._replay_frames_l = []
        self._replay_frames_r = []

    def close_call(self) -> dict[str, Any]:
        with self._lock:
            cancelled = self.phase == "deciding"
            self._decide_progress = None
            self._clear_call_locked()
            again = self._cams is not None and self._cams.armed
            if again:  # the cameras kept watching behind the replay
                self.phase = "armed"
                self.detect_armed = True
            else:
                self.phase = "watching" if self.source_ready else "idle"
                self._set_watching_locked(False)
            job = self._watch_id
        if cancelled:
            LOG.action("Stopped checking the clip")
            self._reopen_demo(job)
        else:
            LOG.action("Closed call, watching for the next shot" if again else "Closed call")
        self._push_state()
        return self.snapshot()

    def keep_replay(self, payload: dict | str | None = None) -> dict[str, Any]:
        """
        Save the current Call clip.

        payload: name/title, note, label (truth), call_correct (bool|None)
        Legacy: a bare note string is still accepted.
        """
        if isinstance(payload, str):
            payload = {"note": payload}
        with self._keep_lock:  # a double click must not save the clip twice
            return self._keep_replay_locked(payload or {})

    def _keep_replay_locked(self, payload: dict) -> dict[str, Any]:
        title = str(payload.get("name") or payload.get("title") or "").strip()
        note = str(payload.get("note") or "").strip()
        truth = str(
            payload.get("outcome")
            or payload.get("label")
            or payload.get("truth_label")
            or ""
        ).strip()
        place = str(payload.get("place") or "").strip()
        verdict = str(payload.get("verdict") or "").strip()
        raw_correct = payload.get("call_correct", payload.get("correct"))
        call_correct: bool | None = None
        if verdict:
            from scorejury.clip_catalog import normalize_verdict, verdict_to_bool

            call_correct = verdict_to_bool(normalize_verdict(verdict))
        elif isinstance(raw_correct, str):
            token = raw_correct.strip().lower()
            if token in ("1", "true", "yes", "y", "correct"):
                call_correct = True
            elif token in ("0", "false", "no", "n", "wrong", "incorrect"):
                call_correct = False
            else:
                call_correct = None
        elif isinstance(raw_correct, bool):
            call_correct = raw_correct
        elif raw_correct is not None:
            call_correct = bool(raw_correct)

        with self._lock:
            if self.call.discarded:
                raise KEEP_NO_FRAMES
            if self.call.kept_path:
                path = self.call.kept_path
                LOG.info(f"Already kept → {path}")
                return {
                    "ok": True,
                    "path": path,
                    "already": True,
                    "state": self.snapshot(),
                }
            ev = self._last_event
            auto_call = getattr(ev.call, "value", str(ev.call)) if ev is not None else ""
        if ev is None or not ev.frames_l:
            raise KEEP_NO_FRAMES

        # If they said the auto call was correct and didn't pick a truth label, use auto
        if call_correct is True and not truth and auto_call:
            truth = str(auto_call)
        path = save_kept_recording(
            ev,
            fps=ev.clip_fps or 15.0,
            title=title,
            note=note,
            truth_label=truth,
            call_correct=call_correct,
            place=place,
            verdict=verdict,
        )
        if not path:
            raise KEEP_NO_FRAMES

        folder_id = Path(path).name
        if truth:
            try:
                from scorejury import labels_store

                labels_store.set_label(
                    folder_id,
                    truth,
                    note=note,
                    source="saved",
                    auto_call=str(auto_call or ""),
                    call_correct=call_correct,
                    title=title,
                )
            except Exception as exc:  # noqa: BLE001
                LOG.warn(f"Could not write label on Keep: {exc}")

        with self._lock:
            self.call.kept_path = path
            self.call.note = note or title
        LOG.action(
            f"Kept replay → {path}",
            detail=title or "",
            hint="Open Label → Kept to review",
        )
        self._push_state()
        return {
            "ok": True,
            "path": path,
            "id": folder_id,
            "already": False,
            "state": self.snapshot(),
        }

    def discard_replay(self) -> dict[str, Any]:
        with self._lock:
            self.call.discarded = True
            # Release heavy frames but keep banner
            if self._last_event is not None:
                self._last_event.frames_l = []
                self._last_event.frames_r = []
                self._last_event.frames_l_clean = []
                self._last_event.frames_r_clean = []
        LOG.action("Discarded replay (auto event may still exist)")
        self._push_state()
        return self.snapshot()

    def replay_control(self, kind: str, value: Any = None) -> dict[str, Any]:
        refresh = False
        with self._lock:
            n = max(1, len(self._replay_frames_l) or int(self.call.frame_n) or 1)
            starts = kind == "play" or (kind == "toggle" and not self.call.playing)
            if starts and self.call.frame_i >= n - 1:  # at the end: play it again
                self.call.frame_i = 0
                refresh = True
            if kind == "play":
                self.call.playing = True
                self._replay_accum = 0.0
            elif kind == "pause":
                self.call.playing = False
                self._replay_accum = 0.0
                refresh = True
            elif kind == "toggle":
                self.call.playing = not self.call.playing
                self._replay_accum = 0.0
                refresh = refresh or not self.call.playing
            elif kind == "step":
                # Exactly one frame (or |delta| frames) — pause first so the
                # replay tick cannot race ahead of this seek.
                delta = int(value) if value is not None else 1
                if delta == 0:
                    delta = 1
                self.call.playing = False
                self._replay_accum = 0.0
                self.call.frame_n = n
                self.call.frame_i = max(0, min(n - 1, int(self.call.frame_i) + delta))
                self.call.metrics = self._metrics_for_frame(self._last_event, self.call.frame_i)
                refresh = True
            elif kind == "seek" and value is not None:
                self.call.playing = False
                self._replay_accum = 0.0
                self.call.frame_n = n
                self.call.frame_i = max(0, min(n - 1, int(value)))
                self.call.metrics = self._metrics_for_frame(self._last_event, self.call.frame_i)
                refresh = True
            elif kind == "speed" and value is not None:
                self.call.speed = float(np.clip(float(value), 0.125, 2.0)) if float(value) else 0.0
                self._replay_accum = 0.0
        if refresh:
            self._publish_replay_frame(force=True)
        self._push_state()
        return self.snapshot()

    def demo_next(self) -> dict[str, Any]:
        return self._demo_step(+1)

    def demo_prev(self) -> dict[str, Any]:
        return self._demo_step(-1)

    def _demo_step(self, by: int) -> dict[str, Any]:
        names = [d.name for d in list_demos()]
        if not names:
            raise demo_missing()
        i = names.index(self.demo_name) if self.demo_name in names else 0
        return self.set_source("demo", names[(i + by) % len(names)])

    def demo_rerun(self) -> dict[str, Any]:
        if self.mode != "demo":
            raise ValueError("Not in demo mode")
        return self.arm()

    # —— align ——
    def align_start(self) -> dict[str, Any]:
        if self._cams is not None and self._cams.problem:
            raise align_need_more(f"Both cameras are needed. {self._cams.problem}")
        with self._lock:
            self._set_watching_locked(False)
            self.phase = "align"
            self.align = AlignClicks()
            self._align_fit = None
        LOG.action("Align started — click posts")
        self._push_state()
        return self.snapshot()

    def align_reset(self) -> dict[str, Any]:
        with self._lock:
            # The saved posts stay in use until new ones are saved
            self.align = AlignClicks()
            self._align_fit = None
        LOG.action("Align clicks reset")
        self._push_state()
        return self.snapshot()

    def align_undo(self) -> dict[str, Any]:
        with self._lock:
            undone = self.align.undo()
            self._align_fit = None
        if undone:
            LOG.action("Took back the last post mark")
        self._push_state()
        return self.snapshot()

    def align_click(self, payload: dict) -> dict[str, Any]:
        if self.phase != "align":
            raise ValueError("Not in align mode")
        side = str(payload.get("side", "")).upper()[:1]
        if side not in ("L", "R"):
            raise ValueError("side must be L or R")
        x = float(payload.get("x", -1))
        y = float(payload.get("y", -1))
        view_w = int(payload.get("view_w") or payload.get("viewW") or 0)
        view_h = int(payload.get("view_h") or payload.get("viewH") or 0)
        with self._lock:
            frame = self._frame_l if side == "L" else self._frame_r
        if frame is None:
            raise ValueError("No frame yet")
        fh, fw = frame.shape[:2]
        if view_w > 0 and view_h > 0:
            mapped = _letterbox_click(x, y, view_w, view_h, fw, fh)
            if mapped is None:
                raise ValueError("Click outside the image")
            fx, fy = mapped
        else:
            fx, fy = int(x), int(y)

        step = self._align_step()
        if self.align.complete:
            raise align_need_more(
                "All the marks are in — press Save posts" if step.done else step.detail
            )
        if step.side != side:
            raise align_wrong_side("LEFT" if step.side == "L" else "RIGHT")

        pt = (fx, fy)
        if step.side == "L" and step.post == "far":
            self.align.far_l.append(pt)
        elif step.side == "L" and step.post == "near":
            self.align.near_l.append(pt)
        elif step.side == "R" and step.post == "far":
            self.align.far_r.append(pt)
        else:
            self.align.near_r.append(pt)
        if self.align.complete:
            self._align_fit = fit = self._fit_align()
            for name in ("far_l", "near_l", "far_r", "near_r"):  # show them where they are used
                setattr(self.align, name, list(getattr(fit.clicks, name)))

        LOG.action(f"Align click {side} ({fx},{fy}) — {step.title}")
        self._push_state()
        return self.snapshot()

    def _fit_align(self) -> AlignFit:
        """Work out the goal plane from the eight marks. Saves nothing."""
        with self._lock:
            fl, fr = self._raw_pair or (None, None)
        if fl is None or fr is None:
            raise ValueError("No frame for plane snap")
        fl, fr = undistort_pair(fl, fr)
        h, w = fl.shape[:2]
        hr, wr = fr.shape[:2]
        s = self._rig()

        clicks = self.align.to_state()

        from scorejury import stereo_config as scfg
        from scorejury.app_common import lock_align_geometry
        from scorejury.cam_angles import angles_note, solve_rig_angles, stereo_projs
        from scorejury.ortho_view import post_radius
        from scorejury.post_marks import snap_all
        from scorejury.stereo_calibrate import intrinsics_for_side, make_proj_for_side
        from scorejury.stereo_config import camera_positions

        focal = float(scfg.FOCAL_FX_SPEC)
        pos_l_t, pos_r_t = camera_positions(s.baseline_m, s.behind_m)
        pos_l = np.asarray(pos_l_t, dtype=np.float64)
        pos_r = np.asarray(pos_r_t, dtype=np.float64)
        # Overlay uses behind=0 convenience poses (same as live Align)
        pos_ol = np.array([-s.baseline_m / 2.0, 0.0, 0.0], dtype=np.float64)
        pos_or = np.array([s.baseline_m / 2.0, 0.0, 0.0], dtype=np.float64)
        h_left = float(s.h_angle_deg)
        h_right = -abs(float(s.h_angle_deg))
        Ks = (intrinsics_for_side("left", focal, w, h), intrinsics_for_side("right", focal, wr, hr))
        snapped = self.align.to_state()
        # Only on a full-size goal: the test rig's poles taper, so their edges aren't upright
        found = snap_all((fl, fr), snapped, Ks, s.v_angle_deg, s.baseline_m, 2.0 * post_radius(True)) if s.gaa_goal else None
        clicks.near_edges = snapped.near_edges = bool(s.gaa_goal)  # where the page says to tap
        sides = dict(pos_l=pos_l, pos_r=pos_r, focal_l=focal, focal_r=focal, wh_l=(w, h), wh_r=(wr, hr))
        if found and (solve_rig_angles(snapped, **sides) or not solve_rig_angles(clicks, **sides)):
            clicks = snapped
        elif found:
            found = 0
        P1, P2 = stereo_projs(
            clicks, pos_l=pos_l, pos_r=pos_r, nominal=(h_left, h_right, s.v_angle_deg),
            focal_l=focal, focal_r=focal, wh_l=(w, h), wh_r=(wr, hr),
        )
        Po1 = make_proj_for_side("left", pos_ol, h_left, s.v_angle_deg, focal, w, h)
        Po2 = make_proj_for_side("right", pos_or, h_right, s.v_angle_deg, focal, wr, hr)
        extend_up = 3.0
        ok, snap_l, snap_r, note = lock_align_geometry(
            clicks, P1, P2, Po1, Po2, s.baseline_m, extend_up, None, None,
        )
        angles = solve_rig_angles(clicks, **sides)
        return AlignFit(
            ok=bool(ok), note=note or "", clicks=clicks, snap_l=snap_l, snap_r=snap_r,
            size=(w, h), focal=focal, angles=angles_note(angles), found=found,
        )

    def align_save(self) -> dict[str, Any]:
        if self.phase != "align":
            raise ValueError("Not in align mode")
        if not self.align.complete:
            raise align_need_more(self._align_step().detail)
        fit = self._align_fit or self._fit_align()
        if not fit.ok:
            raise align_need_more(fit.note or "Plane lock failed")

        s = self._rig()
        path = self._plane_file()
        plane.save_plane(
            s.baseline_m,
            s.behind_m,
            s.h_angle_deg,
            s.v_angle_deg,
            3.0,
            fit.focal,
            *fit.size,
            fit.clicks,
            int(self._orient.left.rotate_deg),
            h_left=float(s.h_angle_deg),
            h_right=-abs(float(s.h_angle_deg)),
            snap_l=fit.snap_l,
            snap_r=fit.snap_r,
            flip_ud=bool(self._orient.left.flip_ud),
            path=path,
            extra={
                "orient": self._orient_key(),
                "cams": list(self._cams.specs) if self._cams is not None else None,
            },
        )
        self._load_plane()
        with self._lock:
            self.phase = "watching"
            self._align_fit = None
        LOG.action(f"Plane saved → {path}", detail=" · ".join(filter(None, (
            fit.angles, None if fit.found is None else f"{fit.found} of 4 posts found in the picture", fit.note,
        ))))
        self._push_state()
        return self.snapshot()

    # —— saved posts ——
    def _plane_file(self) -> Path:
        """Where the posts of the open source are kept."""
        if self.mode == "demo" and self.demo_name:
            return DEMO_PLANES / f"{self.demo_name}.json"
        return plane.PLANE_PATH

    def _load_plane(self) -> None:
        """Posts marked here, else the ones that came with the demo, else the cameras'."""
        if self.practising_lens:
            self.plane_snap, self.aligned = None, False
            return
        data = plane.load_plane(self._plane_file())
        demo = get_demo(self.demo_name) if self.mode == "demo" and self.demo_name else None
        if not data and demo is not None:
            data = plane.load_plane(demo.posts)
        data = data or plane.load_plane()
        self.plane_snap = data or None
        self.aligned = bool(data)
        self._live_post_ov = {"key": None, "l": None, "r": None}

    def _orient_key(self) -> dict[str, Any]:
        return {"left": self._orient.left.to_dict(), "right": self._orient.right.to_dict()}

    def _posts_stale(self) -> bool:
        """The cameras were rotated, swapped or changed, or a lens measured, since the posts were marked."""
        data = self.plane_snap
        if not data or self.mode == "demo":
            return False
        marked = data.get("orient")
        return bool(data.get("stale") or data.get("lens_changed")) or (marked is not None and marked != self._orient_key())

    def _check_marks_fit(self, specs: tuple) -> None:
        """Remember on disk whether the saved posts were marked with these cameras."""
        data = plane.load_plane()
        if not data:
            return
        marked = data.get("cams")
        # Posts saved before we stored their cameras belong to the pair we had
        if marked is None:
            marked = data["cams"] = list(self._last_specs or specs)
        data["stale"] = list(specs) != list(marked)
        write_json_atomic(plane.PLANE_PATH, data)

    def orient_cycle(self, side: str) -> dict[str, Any]:
        if self.mode == "demo":  # practice: the real cameras keep their own setting
            self._orient = cam_orient.cycle_side(self._orient, side)
        else:
            self._orient = cam_orient.cycle_and_save(side, base=self._orient)
        LOG.action(f"Orient {side}: {self._orient.label()}")
        self._push_state()
        return self.snapshot()

    def set_board_detect(self, on: bool) -> dict[str, Any]:
        self._board_detect = bool(on)
        LOG.action(f"Board detect {'on' if on else 'off'}")
        self._push_state()
        return self.snapshot()

    # —— lens calibration ——
    @property
    def practising_lens(self) -> bool:
        return self.mode == "demo" and self.demo_name == LENS_PRACTICE

    def practise_lens(self, on: bool) -> dict[str, Any]:
        """Open the clips of a made board, or go back to what was open before."""
        if on and not self.practising_lens:
            cams = self._cams.specs if self._cams is not None else None
            before = (self.mode, self.demo_name, cams) if self.source_ready else None
            self.set_source("demo", LENS_PRACTICE)
            self._before_practice = before
        elif not on and self.practising_lens:
            before, self._before_practice = self._before_practice, None
            if before is not None:
                return self.set_source(*before)
            self._stop_captures()
            self.lens_pictures.clear()
            use_clip_lenses(None)
            with self._lock:
                self.demo_name, self.phase, self.source_ready = None, "idle", False
                self.source_message = "Pick a source to begin"
            self._load_plane()
            self._push_state()
        return self.snapshot()

    def use_measured_lens(self, lens: CamIntrinsics) -> dict[str, Any]:
        """Start using a lens just measured. On the practice clips, only until they are closed."""
        if self.practising_lens:
            store = replace(load_lens_calib(), _maps={})
            setattr(store, lens.side, lens)
            use_clip_lenses(store)
            truth = json.loads((get_demo(LENS_PRACTICE).path / "truth.json").read_text(encoding="utf-8"))
            true = CamIntrinsics.from_dict(truth | truth[lens.side])
            return {"practice": True, "true_focal": float(true.camera_matrix[0, 0]), "off_px": lens_difference(lens, true)}
        path = save_side_to_store(lens)
        # The marks were made on a picture this lens now straightens differently
        data = plane.load_plane()
        if data:
            data["lens_changed"] = True
            write_json_atomic(plane.PLANE_PATH, data)
        if self.mode == "local":
            self._load_plane()
        self._push_state()
        return {"practice": False, "path": str(path), "mark_posts_again": bool(data)}

    def capture_for_lens(self, side: str) -> np.ndarray:
        """Camera picture before lens straightening and without overlays."""
        with self._lock:
            raw = (self._raw_pair or (None, None))[0 if side.lower().startswith("l") else 1]
            if raw is None:
                raise ValueError("No live frame — open a source first")
            return raw.copy()


SESSION = WebSession()
