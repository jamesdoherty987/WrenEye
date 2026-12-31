"""
Calling a shot that only one camera followed.

The post beside a camera hides whatever goes wide of it, and each camera has a
stretch near its own post that the other can't see. One camera still knows the
direction to the ball in every picture. Its size, and how it falls under
gravity, give the distance, which is good enough for a ball well clear of the
posts. Anything close is left uncalled.

When the other camera had the ball too, but lost it before the line, its
pictures go into the same flight and the distance is no longer in doubt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G = 9.81
DRAG = 0.010         # 1/m: how fast air slows the ball. It changes with spin, wind and speed,
DRAG_SIGMA = 0.007   # so the flight itself decides within this much
PIXEL_SIGMA = 1.5    # how far off the middle of the box is
SIZE_SIGMA = 0.12    # the ball's size, as a share: blur makes it wrong the same way in every picture
EDGE_PX = 4
MIN_FRAMES = 5
MIN_SECONDS = 0.06
MAX_RESIDUAL_PX = 4.0
REACH_S = 0.08       # how far past the last sighting the line may be
CLEAR_M = 0.08       # always this far clear of the post, on top of the doubt
CLEAR_SIGMAS = 2.5
LIKELY_SIGMAS = 1.5  # what the other camera rules out can't leave only unlikely distances
MIN_SHARED = 3       # pictures the second camera needs before it counts
MISSED_FRAMES = 4    # a ball in plain view is found in at least one of this many pictures


@dataclass
class OneCameraShot:
    side: int                       # 0 left, 1 right
    x: float                        # where it crossed the line
    y: float
    sigma: float                    # doubt in x
    frame: float                    # when, in pictures
    path: dict[int, tuple[float, float, float]]


def focal_px(P: np.ndarray) -> float:
    """The lens, in pixels, out of a camera's 3 × 4 matrix."""
    return float(np.linalg.norm(P[0, :3] - (P[0, :3] @ P[2, :3]) * P[2, :3]))


def _rays(P: np.ndarray, uv: np.ndarray) -> np.ndarray:
    d = np.linalg.solve(P[:, :3], np.vstack([uv.T, np.ones(len(uv))])).T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    ahead = np.sign(d @ P[2, :3])
    return d * ahead[:, None]


def _across(rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two directions square to each ray."""
    helper = np.where(np.abs(rays[:, [1]]) < 0.9, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]])
    e1 = np.cross(rays, helper)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    return e1, np.cross(rays, e1)


@dataclass
class _View:
    """What one camera saw of the ball."""
    t: np.ndarray
    rays: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    pos: np.ndarray
    focal: float
    far: np.ndarray
    trust: np.ndarray
    off: np.ndarray | None = None


def _longest(frames: list[int], gap: float) -> list[int]:
    runs: list[list[int]] = []
    for i in frames:
        if runs and i - runs[-1][-1] <= gap:
            runs[-1].append(i)
        else:
            runs.append([i])
    return max(runs, key=len, default=[])


def fit_flight(side: int, dets: list, P: np.ndarray, pos: np.ndarray, radius: float, fps: float, wh: tuple[float, float],
               other: tuple[list, np.ndarray, np.ndarray] | None = None) -> OneCameraShot | None:
    """The flight one camera saw. other is the second camera's (dets, P, pos), when it had the ball too."""
    def whole(d) -> bool:
        """Not cut by the edge of the picture, which moves the middle and shrinks the size."""
        x0, y0, x1, y1 = (float(v) for v in d[3][:4])
        return x0 > EDGE_PX and y0 > EDGE_PX and x1 < wh[0] - EDGE_PX and y1 < wh[1] - EDGE_PX

    seen = [i for i, d in enumerate(dets) if d is not None and float(d[2]) > 0.05 and whole(d)]
    run = _longest(seen, max(3.0, 0.08 * fps))
    if len(run) < MIN_FRAMES or (run[-1] - run[0]) / fps < MIN_SECONDS:
        return None
    boxes = np.array([np.asarray(dets[i][3], dtype=float)[:4] for i in run])
    rays = _rays(P, np.array([[dets[i][0], dets[i][1]] for i in run], dtype=float))
    focal = focal_px(P)
    # Blur stretches a box along its path, so go by the short side
    size = 0.5 * np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    by_size = focal * radius / np.maximum(size, 1.0) / np.maximum(rays @ P[2, :3], 0.2)
    far = np.array([np.median(by_size[max(0, k - 3):k + 4]) for k in range(len(run))])

    t0 = 0.5 * (run[0] + run[-1])
    t = (np.array(run) - t0) / fps
    n = len(run)
    e1, e2 = _across(rays)
    views = [_View(t, rays, e1, e2, pos, focal, far, np.ones(n))]
    if other is not None:
        dets2, P2, pos2 = other
        both = [i for i in range(run[0], run[-1] + 1) if dets2[i] is not None and whole(dets2[i])]
        if len(both) < MIN_SHARED:
            return None
        rays2 = _rays(P2, np.array([[dets2[i][0], dets2[i][1]] for i in both], dtype=float))
        views.append(_View(
            (np.array(both) - t0) / fps, rays2, *_across(rays2), pos2, focal_px(P2),
            np.full(len(both), float(np.median(far))), np.ones(len(both)),
        ))
    gravity = np.array([0.0, -G, 0.0])
    slow = np.zeros(3)  # speed × velocity: what the drag works on
    sol = cov = None
    for _ in range(9):
        rows, rhs = [np.array([[0.0] * 6 + [1.0 / DRAG_SIGMA]])], [np.array([DRAG / DRAG_SIGMA])]

        def measured(view: _View, e: np.ndarray, w: np.ndarray, want) -> None:
            half_t2 = 0.5 * view.t[:, None] ** 2
            rows.append(np.hstack([e, e * view.t[:, None], -half_t2 * (e @ slow)[:, None]]) * w[:, None])
            rhs.append((want + e @ view.pos - half_t2[:, 0] * (e @ gravity)) * w)

        for view in views:
            w = view.trust * view.focal / (PIXEL_SIGMA * view.far)
            measured(view, view.e1, w, 0.0)
            measured(view, view.e2, w, 0.0)
        measured(views[0], rays, views[0].trust / (SIZE_SIGMA * by_size * math.sqrt(n)), by_size)
        A, b = np.vstack(rows), np.concatenate(rhs)
        try:
            cov = np.linalg.inv(A.T @ A)
        except np.linalg.LinAlgError:
            return None
        sol = cov @ (A.T @ b)
        for view in views:
            half_t2 = 0.5 * view.t[:, None] ** 2
            rel = sol[:3] + sol[3:6] * view.t[:, None] + half_t2 * (gravity - sol[6] * slow) - view.pos
            view.far = np.maximum(np.sum(rel * view.rays, axis=1), 0.3)
            view.off = view.focal * np.hypot(np.sum(rel * view.e1, axis=1), np.sum(rel * view.e2, axis=1)) / view.far
            view.trust = 1.0 / np.maximum(1.0, view.off / (2.5 * PIXEL_SIGMA))
        pull = gravity - sol[6] * slow
        slow = float(np.linalg.norm(sol[3:6])) * sol[3:6]
    if any(float(np.sqrt(np.mean(np.minimum(view.off, 40.0) ** 2))) > MAX_RESIDUAL_PX for view in views):
        return None  # it bounced, or it isn't one ball in free flight

    at = lambda s: sol[:3] + sol[3:6] * s + 0.5 * s * s * pull
    # When it met the line, coming in from the field
    fine = np.linspace(t[0] - REACH_S, t[-1] + REACH_S, 400)
    z = np.array([at(s)[2] for s in fine])
    hit = np.nonzero((z[:-1] > 0) & (z[1:] <= 0))[0]
    if not len(hit):
        return None
    k = int(hit[0])
    s = float(fine[k] + (fine[k + 1] - fine[k]) * z[k] / (z[k] - z[k + 1]))
    x, y, _ = at(s)
    v = sol[3:6] + s * pull
    if v[2] > -0.5 or y < 0:
        return None
    # Doubt in x, counting the doubt in when it crossed
    turn = -v[0] / v[2]
    bent = -0.5 * s * s * slow
    J = np.array([1.0, 0.0, turn, s, 0.0, turn * s, bent[0] + turn * bent[2]])
    sigma = math.sqrt(max(0.0, float(J @ cov @ J)))
    path = {i: tuple(float(c) for c in at((i - t0) / fps)) for i in range(run[0], run[-1] + 1)}
    return OneCameraShot(side, float(x), float(y), sigma, s * fps + t0, path)


def sees_ball(
    P: np.ndarray, pos: np.ndarray, xyz, wh: tuple[float, float],
    *, half: float, post_w: float, radius: float, post_top: float = math.inf,
) -> bool:
    """The whole ball is in this camera's picture, and not behind the post beside it."""
    u, v, w = P @ np.array([*xyz, 1.0])
    if w <= 0:
        return False
    r = 0.9 * radius * focal_px(P) / w
    if not (r < u / w < wh[0] - r and r < v / w < wh[1] - r):
        return False
    lens = np.array([pos[0], pos[2]])
    post = np.array([math.copysign(half + 0.5 * post_w, pos[0]), 0.0])
    to_ball, to_post = np.array([xyz[0], xyz[2]]) - lens, post - lens
    away = float(np.hypot(*to_ball))
    along = float(to_post @ to_ball) / max(away, 1e-6)
    if not 0 < along < away or xyz[1] * along / away > post_top:
        return True
    return abs(float(to_post[0] * to_ball[1] - to_post[1] * to_ball[0])) / away > 0.5 * post_w


def one_camera_call(
    dets_l: list, dets_r: list,
    P1: np.ndarray, P2: np.ndarray, pos_l: np.ndarray, pos_r: np.ndarray,
    *, half: float, post_w: float, radius: float, fps: float, wh: tuple[float, float],
) -> tuple[str, OneCameraShot] | None:
    """
    ("goal" or "wide", the shot) when one camera alone makes it clear, else None.

    The direction is sure and the distance isn't, so every distance within the
    doubt is tried. Those where the other camera would have had a good view of
    the ball are out, because it saw nothing. What's left has to agree.
    """
    dets = (dets_l, dets_r)
    Ps = [np.asarray(P, dtype=float) for P in (P1, P2)]
    pos = [np.asarray(p, dtype=float) for p in (pos_l, pos_r)]
    best: tuple[int, str, OneCameraShot] | None = None
    for side in (0, 1):
        other = 1 - side
        shared = sum(d is not None for d in dets[other]) >= MIN_SHARED
        shot = fit_flight(side, dets[side], Ps[side], pos[side], radius, fps, wh,
                          (dets[other], Ps[other], pos[other]) if shared else None)
        if shot is None:
            continue
        path = np.array(list(shot.path.values()))
        if shared:
            # Both had it, so the distance is known: only the doubt at the posts counts
            clear = CLEAR_M + CLEAR_SIGMAS * shot.sigma
            kind = ("goal" if half - abs(shot.x) - radius >= clear else
                    "wide" if abs(shot.x) - radius - half - post_w >= clear else "")
            if kind and (best is None or len(path) > best[0]):
                best = (len(path), kind, shot)
            continue
        across = shot.x - pos[side][0]
        if abs(across) < 0.05:
            continue
        calls, nearest = set(), math.inf
        for sigmas in np.linspace(-CLEAR_SIGMAS, CLEAR_SIGMAS, 21):
            x = shot.x + sigmas * shot.sigma
            stretch = (x - pos[side][0]) / across
            if stretch <= 0:
                calls.add("")
                continue
            there = pos[side] + stretch * (path - pos[side])
            seen = sum(
                sees_ball(Ps[other], pos[other], p, wh, half=half, post_w=post_w, radius=radius) for p in there
            )
            if seen >= MISSED_FRAMES:
                continue
            nearest = min(nearest, abs(sigmas))
            if half - abs(x) - radius >= CLEAR_M:
                calls.add("goal")
            elif abs(x) - radius - half - post_w >= CLEAR_M:
                calls.add("wide")
            else:
                calls.add("")
        if len(calls) != 1 or "" in calls or nearest > LIKELY_SIGMAS:
            continue
        if best is None or len(path) > best[0]:
            best = (len(path), calls.pop(), shot)
    return None if best is None else best[1:]
