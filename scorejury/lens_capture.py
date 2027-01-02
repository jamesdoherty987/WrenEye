"""
Pictures of the calibration board for measuring a lens, one set per camera.

With `auto` on it takes them itself: whenever the board is held still somewhere
new. One person can then hold the board up without anyone at the computer.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import cv2
import numpy as np

from scorejury.charuco_board import detect_board
from scorejury.lens_calib import MIN_CAPTURES, CamIntrinsics

SIDES = ("left", "right")
AUTO_CAPTURES = 14      # a few over the least, so one poor picture matters less
STILL_PX = 1.2          # how far the board may drift between two looks
NEW_SHARE = 0.07        # and how far from every earlier picture it has to be, of the width
MIN_CORNERS = 12
AREAS = (3, 4)          # across, down: the parts of the picture to cover


def side_name(side: str) -> str:
    return "left" if side.strip().lower().startswith("l") else "right"


@dataclass
class _Side:
    frames: list[np.ndarray] = field(default_factory=list)
    corners: list[dict[int, np.ndarray]] = field(default_factory=list)
    last: dict[int, np.ndarray] = field(default_factory=dict)
    note: str = ""


def _moved(a: dict[int, np.ndarray], b: dict[int, np.ndarray]) -> float | None:
    """How far the board moved between two pictures, in pixels. None when too little of it is in both."""
    both = a.keys() & b.keys()
    if len(both) < 6:
        return None
    return float(np.mean([np.linalg.norm(a[i] - b[i]) for i in both]))


class LensPictures:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sides = {s: _Side() for s in SIDES}
        self.auto = False

    def clear(self, side: str | None = None) -> None:
        with self._lock:
            for s in SIDES if side is None else (side_name(side),):
                self._sides[s] = _Side()
            self.auto = False

    def frames(self, side: str) -> list[np.ndarray]:
        with self._lock:
            return list(self._sides[side_name(side)].frames)

    def add(self, side: str, frame: np.ndarray) -> int | None:
        """Take this picture. None when the board isn't in it."""
        seen = self._find(frame)
        if seen is None:
            return None
        with self._lock:
            return self._keep(self._sides[side_name(side)], frame, seen)

    def watch(self, side: str, frame: np.ndarray) -> bool:
        """Look at a live picture, and take it if the board is still and somewhere new."""
        s = self._sides[side_name(side)]
        if not self.auto or len(s.frames) >= AUTO_CAPTURES:
            return False
        seen = self._find(frame)
        with self._lock:
            if s is not self._sides[side_name(side)]:
                return False  # cleared meanwhile
            before, s.last = s.last, seen or {}
            if not seen or len(seen) < MIN_CORNERS:
                s.note = "search"
                return False
            drift = _moved(seen, before)
            if drift is None or drift > STILL_PX:
                s.note = "hold"
                return False
            apart = NEW_SHARE * frame.shape[1]
            if any((m := _moved(seen, old)) is not None and m < apart for old in s.corners):
                s.note = "move"
                return False
            self._keep(s, frame, seen)
            s.note = "taken"
            if all(len(x.frames) >= AUTO_CAPTURES for x in self._sides.values()):
                self.auto = False
            return True

    @staticmethod
    def _find(frame: np.ndarray) -> dict[int, np.ndarray] | None:
        got = detect_board(frame, draw=False)
        if not got.found:
            return None
        return {int(i): c for i, c in zip(got.charuco_ids.ravel(), got.charuco_corners.reshape(-1, 2))}

    @staticmethod
    def _keep(s: _Side, frame: np.ndarray, seen: dict[int, np.ndarray]) -> int:
        s.frames.append(frame.copy())
        s.corners.append(seen)
        return len(s.frames)

    def status(self) -> dict:
        with self._lock:
            return {
                "auto": self.auto,
                "need": MIN_CAPTURES,
                "auto_target": AUTO_CAPTURES,
                "areas": list(AREAS),
                "captures": {k: len(s.frames) for k, s in self._sides.items()},
                "covered": {k: self._covered(s) for k, s in self._sides.items()},
                "note": {k: ("done" if len(s.frames) >= AUTO_CAPTURES else s.note) if self.auto else "" for k, s in self._sides.items()},
            }

    @staticmethod
    def _covered(s: _Side) -> list[bool]:
        """Which parts of the picture the board has been in, row by row."""
        across, down = AREAS
        hit = np.zeros((down, across), int)
        for frame, corners in zip(s.frames, s.corners):
            h, w = frame.shape[:2]
            for x, y in corners.values():
                hit[min(int(y / h * down), down - 1), min(int(x / w * across), across - 1)] += 1
        return [bool(v >= 4) for v in hit.ravel()]


def lens_difference(a: CamIntrinsics, b: CamIntrinsics) -> float:
    """
    How differently two lenses see the same thing, in pixels, typically over the
    picture. Turning the whole camera a touch doesn't count: marking the posts
    works out where it points.
    """
    w, h = b.image_width, b.image_height
    u, v = np.meshgrid(np.linspace(0.04, 0.96, 12) * w, np.linspace(0.04, 0.96, 18) * h)
    uv = np.stack([u, v], -1).reshape(-1, 1, 2)
    rays = []
    for cam in (a, b):
        r = cv2.convertPointsToHomogeneous(cv2.undistortPoints(uv, cam.camera_matrix, cam.dist_coeffs)).reshape(-1, 3)
        rays.append(r / np.linalg.norm(r, axis=1, keepdims=True))
    U, _, Vt = np.linalg.svd(rays[0].T @ rays[1])
    turn = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
    return float(np.median(np.linalg.norm(rays[0] @ turn - rays[1], axis=1))) * float(b.camera_matrix[0, 0])
