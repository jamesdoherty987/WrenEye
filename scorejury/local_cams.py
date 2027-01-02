"""
The two USB cameras plugged into this computer, and the shot recorder.

CameraPair reads both cameras on background threads and hands out pictures taken
at the same moment. ShotWatcher turns a stream of those into clips: it keeps the
last few seconds, starts recording on motion and stops once things go quiet.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from scorejury import stereo_plane_calib as plane
from scorejury.auto_exposure import prefer_short_shutter
from scorejury.settings import AppSettings
from scorejury.sky_motion import SkyMotionDetector, is_significant_motion

REOPEN_EVERY_S = 3.0
FIRST_FRAME_S = 6.0
OPEN_FRAME_S = 3.0  # a working camera sends its first picture well within this
SIDES = ("left", "right")
# Opening a silent camera can take ten seconds and can't be interrupted
_reopening: set[threading.Thread] = set()


def find_cameras() -> tuple[int | str | None, int | str | None, str | None]:
    """
    (left, right, side with no picture). With only one working camera it keeps
    the side it had last time; the other is None if nothing is plugged in there.
    """
    try:
        return (*plane.resolve_camera_pair(None, None), None)
    except plane.OnlyOneCamera as exc:
        other = exc.silent[0] if exc.silent else None
        side = plane.saved_side(exc.live)
        if side is None:  # same order as when both work: lower number is left
            side = "right" if other is not None and other < exc.live else "left"
        if side == "left":
            return exc.live, other, "right"
        return other, exc.live, "left"


def _pack(frame: np.ndarray) -> np.ndarray:
    """One channel for a black-and-white camera: a third of the memory."""
    if frame.ndim == 2:
        return frame
    dots = frame[::16, ::16]
    if np.array_equal(dots[..., 0], dots[..., 1]) and np.array_equal(dots[..., 1], dots[..., 2]):
        return cv2.extractChannel(frame, 1)
    return frame


@dataclass
class Clip:
    """Raw camera pictures (not rotated; one channel if grey), oldest first."""

    frames_l: list[np.ndarray]
    frames_r: list[np.ndarray]
    times_l: list[float]  # when each picture arrived, seconds
    times_r: list[float]

    @property
    def fps(self) -> float:
        span = self.times_l[-1] - self.times_l[0]
        return float(np.clip((len(self.times_l) - 1) / max(span, 1e-3), 5.0, 120.0))


class ShotWatcher:
    """Feed it synced pairs; it returns a Clip when a flight has finished."""

    def __init__(self, s: AppSettings) -> None:
        self.pre_roll_s = float(s.pre_roll_s)
        self.lost_s = max(0.3, float(s.lost_s))
        self.max_s = max(2.0, float(s.max_buffer_s))
        self.cooldown_s = max(0.2, float(s.motion_cooldown_s))
        self.hits_needed = max(1, int(s.motion_hit_frames))
        self.min_frames = max(6, int(s.min_track_frames))
        self.record_fps = float(s.record_fps)
        self.scale = float(np.clip(s.motion_scale, 0.25, 1.0))
        self._motion = [
            SkyMotionDetector(
                warmup_frames=s.motion_warmup_frames,
                min_blob_area=s.motion_min_blob_area,
                max_blob_area=s.motion_max_blob_area,
                diff_threshold=s.motion_diff_threshold,
                max_mask_frac=s.motion_max_mask_frac,
            )
            for _ in range(2)
        ]
        self._pairs: deque[tuple[float, float, np.ndarray, np.ndarray]] = deque()
        self.recording = False
        self.reset()

    def reset(self) -> None:
        """Forget everything seen so far (call when watching starts)."""
        for det in self._motion:
            det.reset()
        self._pairs.clear()
        self.recording = False
        self._hits = 0
        self._started = self._last_motion = 0.0
        self._quiet_until = 0.0

    @property
    def ready(self) -> bool:
        return all(det.ready for det in self._motion)

    def _moving(self, raw_l: np.ndarray, raw_r: np.ndarray) -> bool:
        """Something ball-sized moved in either camera (not a knock or a light change)."""
        results = [
            det.process(cv2.resize(
                raw, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA,
            ))
            for det, raw in zip(self._motion, (raw_l, raw_r))
        ]
        if any(r.shake for r in results):
            return False
        return any(r.ready and is_significant_motion(r) for r in results)

    def feed(
        self, t: float, t_r: float, raw_l: np.ndarray, raw_r: np.ndarray,
    ) -> Clip | None:
        """One pair; t and t_r are when the left and right pictures arrived."""
        raw_l, raw_r = _pack(raw_l), _pack(raw_r)
        moving = self._moving(raw_l, raw_r)
        self._hits = self._hits + 1 if moving else 0
        self._pairs.append((t, t_r, raw_l, raw_r))

        if not self.recording:
            while self._pairs and t - self._pairs[0][0] > self.pre_roll_s:
                self._pairs.popleft()
            if self._hits >= self.hits_needed and t >= self._quiet_until:
                self.recording = True
                self._started = self._last_motion = t
            return None

        if moving:
            self._last_motion = t
        if t - self._last_motion < self.lost_s and t - self._started < self.max_s:
            return None

        pairs = list(self._pairs)
        self._pairs.clear()
        self.recording = False
        self._hits = 0
        self._quiet_until = t + self.cooldown_s
        if len(pairs) < self.min_frames:
            return None
        return Clip(
            frames_l=[p[2] for p in pairs],
            frames_r=[p[3] for p in pairs],
            times_l=[p[0] for p in pairs],
            times_r=[p[1] for p in pairs],
        )


class CameraPair:
    """Both cameras running. Pictures in, latest synced pair and clips out."""

    def __init__(
        self,
        left: int | str | None,
        right: int | str | None,
        settings: AppSettings,
        *,
        dead: str | None = None,
        on_clip: Callable[[Clip], None],
        on_status: Callable[[], None],
    ) -> None:
        """
        One camera is enough to start: the other side shows its problem and is
        retried. `dead`: the side already known to give no picture.
        """
        self.specs: list[int | str | None] = [left, right]
        self._fps = float(settings.record_fps)
        self._dead = dead
        self._size = (int(settings.capture_width), int(settings.capture_height))
        self._uids = {c["index"]: c["uid"] for c in plane.named_cameras()}
        self._on_clip = on_clip
        self._on_status = on_status
        self._lock = threading.Lock()
        self._latest: tuple[np.ndarray | None, np.ndarray | None] | None = None
        self._seq = 0
        self._stop = threading.Event()
        self._retry_at = [0.0, 0.0]
        self._tries = [0, 0]
        self._retrying: list[threading.Thread | None] = [None, None]
        self.watcher = ShotWatcher(settings)
        self.armed = False
        self._arm_reset = False
        self._new_frame = threading.Event()
        self._pair_times: deque[float] = deque(maxlen=60)
        self.problem = ""  # shown to the operator, e.g. a camera was unplugged
        self.problems = ["", ""]  # the same per side, shown in place of its picture

        for thread in list(_reopening):  # may still hold a camera we need
            thread.join(timeout=15.0)
        try:
            self._start_readers()
        except RuntimeError:
            if self._fps <= 0:
                raise
            # Too fast for this USB port or driver: let the cameras choose
            self._fps = 0.0
            self._start_readers()
        self._thread = threading.Thread(target=self._loop, name="scorejury-cams", daemon=True)
        self._thread.start()

    def _start_readers(self) -> None:
        caps: list[cv2.VideoCapture | None] = [None, None]
        failed: Exception | None = None
        for i, spec in enumerate(self.specs):
            if spec is None or SIDES[i] == self._dead:
                continue
            try:
                caps[i] = self._open(spec, self._fps)
            except RuntimeError as exc:
                failed = exc
        if caps == [None, None]:
            raise failed or RuntimeError("No camera to open.")
        self._readers = [
            plane.LatestFrameCam(cap, side, rest_s=0.0, on_frame=self._new_frame)
            for cap, side in zip(caps, SIDES)
        ]
        for i, cap in enumerate(caps):
            if cap is None:
                self.problems[i] = self._describe(i)
        try:
            self._wait_first_frames()
        except Exception:
            self._release()
            raise

    def _open(self, spec: int | str, fps: float) -> cv2.VideoCapture:
        cap = plane.open_one_camera(
            spec, width=self._size[0], height=self._size[1], fps=fps,
        )
        # Windows opens a camera with a bad cable and then hands out black pictures
        deadline = time.perf_counter() + OPEN_FRAME_S
        while True:
            ok, frame = cap.read()
            if ok and frame is not None and frame.any():
                break
            if time.perf_counter() > deadline:
                cap.release()
                raise RuntimeError(f"No picture from camera {spec}.")
            time.sleep(0.01)
        try:
            prefer_short_shutter(cap)
        except Exception:  # noqa: BLE001 - not every driver lets us set exposure
            pass
        return cap

    def _wait_first_frames(self) -> None:
        deadline = time.time() + FIRST_FRAME_S
        while True:
            ok = [r.cap is None or r.read_ts(retries=1)[0] for r in self._readers]
            if all(ok):
                return
            if time.time() > deadline:
                dead = " and ".join(side for side, good in zip(SIDES, ok) if not good)
                raise RuntimeError(
                    f"No picture from the {dead} camera. Plug each camera into its own "
                    "USB port (not both into one hub) and try again."
                )
            time.sleep(0.05)

    # -- used by the session --
    # The pictures are shared with the recorder: copy before drawing on them
    def latest(self) -> tuple[int, np.ndarray | None, np.ndarray | None] | None:
        """(number, left, right); the number changes when there is a new pair.
        A side with no working camera is None."""
        with self._lock:
            return None if self._latest is None else (self._seq, *self._latest)

    def fps(self) -> float:
        """Synced pairs per second, measured."""
        t = list(self._pair_times)
        if len(t) < 2 or time.perf_counter() - t[-1] > 1.0:
            return 0.0
        return (len(t) - 1) / max(t[-1] - t[0], 1e-3)

    def arm(self, on: bool) -> None:
        self._arm_reset = True  # the camera thread owns the watcher
        self.armed = bool(on)

    def status(self) -> str:
        if self.problem:
            return self.problem
        if not self.armed:
            return ""
        if self.watcher.recording:
            return "Recording…"
        return "Watching for the ball" if self.watcher.ready else "Getting ready…"

    def close(self) -> None:
        with self._lock:  # a retry must not attach its camera after this
            self._stop.set()
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._release()

    def _release(self) -> None:
        for reader in self._readers:
            reader.release()

    # -- camera thread --
    def _current_spec(self, i: int) -> int | str | None:
        """Today's number for this USB port (Macs renumber when one is unplugged)."""
        if self.specs[i] is None:  # take a newly plugged in one, where we can tell
            other = self._uids.get(self.specs[1 - i])
            return next(
                (c["index"] for c in plane.named_cameras() if not c["extra"] and c["uid"] != other),
                None,
            )
        uid = self._uids.get(self.specs[i])
        if uid is None:
            return self.specs[i]
        return next((c["index"] for c in plane.named_cameras() if c["uid"] == uid), None)

    def _describe(self, i: int) -> str:
        side = SIDES[i].capitalize()
        if self.specs[i] is None:
            return f"{side} camera not found. Plug it in, then turn the cameras on again."
        return f"No picture from the {SIDES[i]} camera. Check its USB cable."

    def _retry(self, i: int) -> None:
        """Try a lost camera again, on its own thread so the other keeps running."""
        thread = self._retrying[i]
        if (thread is not None and thread.is_alive()) or time.time() < self._retry_at[i]:
            return
        thread = threading.Thread(
            target=self._reopen, args=(i,), name=f"scorejury-reopen-{SIDES[i]}", daemon=True,
        )
        self._retrying[i] = thread
        _reopening.add(thread)
        thread.start()

    def _reopen(self, i: int) -> None:
        try:
            self._readers[i].drop_capture()  # a device can't be opened twice
            spec = self._current_spec(i)
            if spec is None or self._stop.is_set():
                return
            self._tries[i] += 1
            # Every other try lets the camera choose its speed: ours may be too
            # fast for this USB port or driver
            cap = self._open(spec, self._fps if self._tries[i] % 2 == 0 else 0.0)
            with self._lock:
                stopped = self._stop.is_set()
                if not stopped:
                    self._tries[i] = 0
                    self._readers[i].replace_capture(cap)
            if stopped:
                cap.release()
        except RuntimeError:
            pass  # still unplugged; try again shortly
        finally:
            self._retry_at[i] = time.time() + REOPEN_EVERY_S
            _reopening.discard(threading.current_thread())

    def _loop(self) -> None:
        seen = [0, 0]
        last_pair = 0.0
        # A little under one period, so timing jitter doesn't drop every other picture
        min_gap = 0.75 / self.watcher.record_fps
        last_status = ""
        while not self._stop.is_set():
            if self._arm_reset:
                self._arm_reset = False
                self.watcher.reset()

            lost = [
                r.cap is None or r.is_stale() or bool(p) and not r.read_ts(retries=1)[0]
                for r, p in zip(self._readers, self.problems)
            ]
            self.problems = [self._describe(i) if bad else "" for i, bad in enumerate(lost)]
            self.problem = " ".join(p for p in self.problems if p)
            if any(lost):
                self.watcher.reset()
                for i, bad in enumerate(lost):
                    # Just reopened: give it time to send its first picture
                    if bad and (self._readers[i].cap is None or self._readers[i].is_stale()):
                        self._retry(i)

            seqs = [r.frame_seq() for r in self._readers]
            if (
                not all(lost)
                and all(bad or a != b for bad, a, b in zip(lost, seqs, seen))
                and time.perf_counter() - last_pair >= min_gap
            ):
                (ok_l, raw_l, t_l), (ok_r, raw_r, t_r) = (
                    (False, None, 0.0) if bad else r.read_ts(retries=1, copy=False)
                    for r, bad in zip(self._readers, lost)
                )
                if (ok_l or lost[0]) and (ok_r or lost[1]):
                    seen = seqs
                    last_pair = time.perf_counter()
                    self._pair_times.append(last_pair)
                    with self._lock:
                        self._latest = (raw_l, raw_r)
                        self._seq += 1
                    if (
                        self.armed and ok_l and ok_r
                        and abs(t_l - t_r) <= plane.MAX_PAIR_SKEW_S
                    ):
                        clip = self.watcher.feed(t_l, t_r, raw_l, raw_r)
                        if clip is not None:
                            self._on_clip(clip)

            status = self.status()
            if status != last_status:
                last_status = status
                self._on_status()
            if all(lost):
                self._stop.wait(0.2)
            else:
                self._new_frame.wait(0.2)
                self._new_frame.clear()
