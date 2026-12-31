"""
Calling a shot that only one camera followed.

The post beside a camera hides whatever goes wide of it, and each camera has a
stretch near its own post that the other can't see. One camera still knows the
direction to the ball in every picture. Its size, and how it falls under
gravity, give the distance, which is good enough for a ball well clear of the
posts. Anything close is left uncalled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G = 9.81
DRAG = 0.0127        # 1/m: how fast air slows a size 5 ball
PIXEL_SIGMA = 1.5    # how far off the middle of the box is
SIZE_SIGMA = 0.09    # the ball's size, as a share: blur makes it wrong the same way in every picture
MIN_FRAMES = 6
MIN_SECONDS = 0.10
MAX_RESIDUAL_PX = 4.0
REACH_S = 0.08       # how far past the last sighting the line may be
CLEAR_M = 0.15       # always this far clear of the post, on top of the doubt
CLEAR_SIGMAS = 2.5


@dataclass
class OneCameraShot:
    side: int                       # 0 left, 1 right
    x: float                        # where it crossed the line
    y: float
    sigma: float                    # doubt in x
    frame: float                    # when, in pictures
    path: dict[int, tuple[float, float, float]]


def _rays(P: np.ndarray, uv: np.ndarray) -> np.ndarray:
    d = np.linalg.solve(P[:, :3], np.vstack([uv.T, np.ones(len(uv))])).T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    ahead = np.sign(d @ P[2, :3])
    return d * ahead[:, None]


def _longest(frames: list[int], gap: float) -> list[int]:
    runs: list[list[int]] = []
    for i in frames:
        if runs and i - runs[-1][-1] <= gap:
            runs[-1].append(i)
        else:
            runs.append([i])
    return max(runs, key=len, default=[])


def fit_flight(side: int, dets: list, P: np.ndarray, pos: np.ndarray, radius: float, fps: float) -> OneCameraShot | None:
    seen = [i for i, d in enumerate(dets) if d is not None and float(d[2]) > 0.05]
    run = _longest(seen, max(3.0, 0.08 * fps))
    if len(run) < MIN_FRAMES or (run[-1] - run[0]) / fps < MIN_SECONDS:
        return None
    boxes = np.array([np.asarray(dets[i][3], dtype=float)[:4] for i in run])
    rays = _rays(P, np.array([[dets[i][0], dets[i][1]] for i in run], dtype=float))
    focal = float(np.linalg.norm(P[0, :3] - (P[0, :3] @ P[2, :3]) * P[2, :3]))
    # Blur stretches a box along its path, so go by the short side
    size = 0.5 * np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    by_size = focal * radius / np.maximum(size, 1.0) / np.maximum(rays @ P[2, :3], 0.2)
    far = np.array([np.median(by_size[max(0, k - 3):k + 4]) for k in range(len(run))])

    t0 = 0.5 * (run[0] + run[-1])
    t = (np.array(run) - t0) / fps
    n = len(run)
    helper = np.where(np.abs(rays[:, [1]]) < 0.9, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]])
    e1 = np.cross(rays, helper)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(rays, e1)
    pull = np.array([0.0, -G, 0.0])
    trust = np.ones(n)
    sol = cov = None
    for _ in range(7):
        bend = 0.5 * t[:, None] ** 2 * pull
        rows, rhs = [], []
        for e, w, want in (
            (e1, trust * focal / (PIXEL_SIGMA * far), 0.0),
            (e2, trust * focal / (PIXEL_SIGMA * far), 0.0),
            (rays, trust / (SIZE_SIGMA * by_size * math.sqrt(n)), by_size),
        ):
            rows.append(np.hstack([e, e * t[:, None]]) * w[:, None])
            rhs.append((want + e @ pos - np.sum(e * bend, axis=1)) * w)
        A, b = np.vstack(rows), np.concatenate(rhs)
        try:
            cov = np.linalg.inv(A.T @ A)
        except np.linalg.LinAlgError:
            return None
        sol = cov @ (A.T @ b)
        p = sol[:3] + sol[3:] * t[:, None] + bend
        rel = p - pos
        far = np.maximum(np.sum(rel * rays, axis=1), 0.3)
        off = focal * np.hypot(np.sum(rel * e1, axis=1), np.sum(rel * e2, axis=1)) / far
        trust = 1.0 / np.maximum(1.0, off / (2.5 * PIXEL_SIGMA))
        pull = np.array([0.0, -G, 0.0]) - DRAG * np.linalg.norm(sol[3:]) * sol[3:]
    if float(np.sqrt(np.mean(np.minimum(off, 40.0) ** 2))) > MAX_RESIDUAL_PX:
        return None  # it bounced, or it isn't one ball in free flight

    at = lambda s: sol[:3] + sol[3:] * s + 0.5 * s * s * pull
    # When it met the line, coming in from the field
    fine = np.linspace(t[0] - REACH_S, t[-1] + REACH_S, 400)
    z = np.array([at(s)[2] for s in fine])
    hit = np.nonzero((z[:-1] > 0) & (z[1:] <= 0))[0]
    if not len(hit):
        return None
    k = int(hit[0])
    s = float(fine[k] + (fine[k + 1] - fine[k]) * z[k] / (z[k] - z[k + 1]))
    x, y, _ = at(s)
    v = sol[3:] + s * pull
    if v[2] > -0.5 or y < 0:
        return None
    # Doubt in x, counting the doubt in when it crossed
    turn = -v[0] / v[2]
    J = np.array([1.0, 0.0, turn, s, 0.0, turn * s])
    sigma = math.sqrt(max(0.0, float(J @ cov @ J)))
    path = {i: tuple(float(c) for c in at((i - t0) / fps)) for i in range(run[0], run[-1] + 1)}
    return OneCameraShot(side, float(x), float(y), sigma, s * fps + t0, path)


def one_camera_call(
    dets_l: list, dets_r: list,
    P1: np.ndarray, P2: np.ndarray, pos_l: np.ndarray, pos_r: np.ndarray,
    *, half: float, post_w: float, radius: float, fps: float, wh: tuple[float, float],
) -> tuple[str, OneCameraShot] | None:
    """("goal" or "wide", the shot) when one camera alone makes it clear, else None."""
    best: tuple[float, str, OneCameraShot] | None = None
    for side, dets in enumerate((dets_l, dets_r)):
        P, pos = ((P1, pos_l), (P2, pos_r))[side]
        shot = fit_flight(side, dets, np.asarray(P, dtype=float), np.asarray(pos, dtype=float), radius, fps)
        if shot is None:
            continue
        need = CLEAR_M + CLEAR_SIGMAS * shot.sigma
        inside = half - abs(shot.x) - radius
        outside = abs(shot.x) - radius - half - post_w
        call, clear = ("goal", inside) if inside > 0 else ("wide", outside)
        if clear < need or not _other_blind(shot, 1 - side, (P1, P2), half, wh):
            continue
        if best is None or clear / need > best[0]:
            best = (clear / need, call, shot)
    return None if best is None else best[1:]


def _other_blind(shot: OneCameraShot, other: int, Ps, half: float, wh: tuple[float, float]) -> bool:
    """
    The other camera had a reason to miss it: out of its picture, or behind the
    post beside it. A ball it should have seen but didn't is more likely a bird.
    """
    P = np.asarray(Ps[other], dtype=float)
    side = 1.0 if other else -1.0
    clear = 0
    for x, y, z in shot.path.values():
        u, v, w = P @ np.array([x, y, z, 1.0])
        in_shot = w > 0 and 0 < u / w < wh[0] and 0 < v / w < wh[1]
        clear += in_shot and side * x < half
    return clear <= 0.34 * len(shot.path)
