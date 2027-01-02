"""
Moving the post marks onto the posts.

A tap is a pixel or two off, and that is enough to put the ball 5 to 20 cm off at
the line. The edges of a post are long and straight, so a line fitted to them is
good to a fraction of a pixel. The far post has both edges in the picture, and its
mark goes down the middle. Of the near post one edge is enough: every line up the
side of a post is upright too, and that is all the near marks are used for.

Meant for the straight pipes of a full-size goal, not for poles that taper.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

REACH = 0.02            # how far a tap may be out, of the picture's width
WIDTHS = np.linspace(0.75, 1.25, 11)  # how wide the far post may look, of what its distance says
MIN_LENGTH = 0.02       # marks closer together than this, of the height, say too little
MIN_EDGE = 1.2          # grey levels across the edge, on average
PARTS = 6               # a line is checked in this many parts
STANDS_OUT = 2.5        # times stronger than the clutter around it


def _edges(gray: np.ndarray, a: np.ndarray, b: np.ndarray, reach: int):
    """
    How strong a straight edge is for every way of moving the two marks sideways:
    (strength [i, j], plain mean [i, j], offsets, direction), positive where it gets
    brighter to the right. The strength tells edges from clutter, and the mean is smooth,
    so it places them better.
    """
    along = b - a
    length = float(np.linalg.norm(along))
    side = np.array([-along[1], along[0]]) / length
    if side[0] < 0:
        side = -side
    n = PARTS * int(np.clip(length / PARTS, 4, 40))
    t = np.linspace(0.0, 1.0, n)
    off = np.arange(-reach - 1, reach + 2, 0.5)
    at = a + t[:, None] * along
    xs = (at[:, :1] + off * side[0]).astype(np.float32)
    ys = (at[:, 1:] + off * side[1]).astype(np.float32)
    strip = cv2.remap(gray, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inside = (xs >= 1) & (ys >= 1) & (xs < gray.shape[1] - 2) & (ys < gray.shape[0] - 2)
    step = np.zeros_like(strip)
    step[:, 2:-2] = strip[:, 4:] - strip[:, :-4]       # over 2 px, as the lens softens an edge
    step[~inside] = 0.0
    # One bright leaf or line must not count for more than the rest of the post
    step = np.clip(step, -40.0, 40.0)
    score = np.zeros((len(off), len(off)), np.float32)
    mean = np.zeros_like(score)
    rows = np.arange(n)
    for i in range(len(off)):
        col = i + t[:, None] * (np.arange(len(off)) - i)
        lo = np.minimum(col.astype(int), len(off) - 2)
        part = col - lo
        found = (1 - part) * step[rows[:, None], lo] + part * step[rows[:, None], lo + 1]
        # An edge has to be there all the way along, so it is as good as its weaker half
        parts = np.sort(found.reshape(PARTS, -1, len(off)).mean(axis=1), axis=0)
        mean[i] = parts.mean(axis=0)
        score[i] = np.maximum(parts[:PARTS // 2].mean(axis=0), 0.0) + np.minimum(parts[-(PARTS // 2):].mean(axis=0), 0.0)
    return score, mean, off, side


def _peak(score: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, float] | None:
    """The strongest edge in `score` to a fraction of a step, or None if nothing stands out."""
    i, j = np.unravel_index(int(np.argmax(score)), score.shape)
    top = float(score[i, j])
    clutter = float(np.median(np.abs(score))) + 1e-6
    if top < MIN_EDGE or top < STANDS_OUT * clutter:
        return None
    if not (0 < i < len(off) - 1 and 0 < j < len(off) - 1):
        return None
    # The top is a tilted ridge, so both ways are fitted together
    di, dj = np.mgrid[-1:2, -1:2]
    A = np.stack([di**2, dj**2, di * dj, di, dj, np.ones_like(di)], -1).reshape(-1, 6).astype(float)
    c = np.linalg.lstsq(A, score[i - 1:i + 2, j - 1:j + 2].ravel().astype(float), rcond=None)[0]
    try:
        d = np.linalg.solve([[2 * c[0], c[2]], [c[2], 2 * c[1]]], [-c[3], -c[4]])
    except np.linalg.LinAlgError:
        d = np.zeros(2)
    if np.abs(d).max() > 1.0:
        d = np.zeros(2)
    return (np.array([off[i], off[j]]) + d * (off[1] - off[0])), top


def snap_marks(frame: np.ndarray, marks, *, far: bool, width=None) -> list[tuple[float, float]] | None:
    """
    The two marks of one post, moved sideways onto it. None when it can't be made out.
    `width` is how wide the far post should look at each mark, in pixels.
    """
    if len(marks) < 2:
        return None
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    a, b = (np.array(m[:2], dtype=np.float64) for m in marks[:2])
    if np.linalg.norm(b - a) < MIN_LENGTH * h:
        return None
    gray = cv2.GaussianBlur(gray, (0, 0), 0.8).astype(np.float32)
    reach = REACH * w
    if not far:
        score, _, off, side = _edges(gray, a, b, round(reach))
        got = _peak(np.abs(score), off)
        if got is None:
            return None
        # The longer the line, the better it says which way is up
        found = [np.array(p) for p in _moved(a, b, side, got[0])]
        for _ in range(3):
            longer = _stretched(gray, *found)
            _, mean, off, side = _edges(gray, *longer, 4)
            got = _peak(np.abs(mean), off)
            if got is None:
                break
            found = [np.array(p) for p in _moved(*longer, side, got[0])]
        return [(float(x), float(y)) for x, y in found]

    wide = np.asarray(width if width is not None else (0.02 * w, 0.02 * w), dtype=np.float64)
    score, mean, off, side = _edges(gray, a, b, round(reach + wide.max()))
    strong, n = np.abs(score), len(off)
    best, best_strength = None, 0.0
    for ra in WIDTHS:
        for rb in WIDTHS:
            if abs(ra - rb) > 0.11:
                continue
            ka, kb = (int(round(r * v / 0.5)) for r, v in zip((ra, rb), wide))
            # Both edges show, a post's width apart. Light and shade down the post can look
            # like an edge too, so the nearer to the width it should have, the better.
            likely = np.exp(-0.5 * (np.log(ra) ** 2 + np.log(rb) ** 2) / 0.12**2)
            both = likely * np.minimum(strong[:n - ka, :n - kb], strong[ka:, kb:])
            i, j = np.unravel_index(int(np.argmax(both)), both.shape)
            out = max(abs(off[i] + ka / 4), abs(off[j] + kb / 4))
            if both[i, j] > best_strength and out <= reach:
                best, best_strength = ((i, j), (i + ka, j + kb)), float(both[i, j])
    if best is None:
        return None
    lines = []
    for ci, cj in best:
        sign = np.sign(score[ci, cj])
        li, lj = max(ci - 3, 0), max(cj - 3, 0)
        pi, pj = np.unravel_index(int(np.argmax(sign * mean[li:ci + 4, lj:cj + 4])), mean[li:ci + 4, lj:cj + 4].shape)
        around = np.s_[max(li + pi - 1, 0):li + pi + 2, max(lj + pj - 1, 0):lj + pj + 2]
        only = np.zeros_like(score)
        only[around] = sign * mean[around]
        got = _peak(only, off)
        if got is None or got[1] < STANDS_OUT * float(np.median(strong)):
            return None
        lines.append(got[0])
    ratio = (lines[1] - lines[0]) / wide
    if ratio.min() < 0.7 or ratio.max() > 1.35 or np.ptp(ratio) > 0.2:
        return None  # one of them is not an edge of the post
    return _moved(a, b, side, (lines[0] + lines[1]) / 2)


def _stretched(gray: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same line, made longer both ways for as long as the edge goes on."""
    h, w = gray.shape
    along = (b - a) / np.linalg.norm(b - a)
    side = np.array([-along[1], along[0]])
    half = np.linalg.norm(b - a) / 2
    middle = (a + b) / 2

    def step(at: np.ndarray) -> np.ndarray:
        """How much brighter one side is than the other, at points `at` along the line."""
        p = middle + at[:, None] * along
        one, two = (cv2.remap(gray, *(p + d * side).astype(np.float32).T[:, :, None], cv2.INTER_LINEAR)[:, 0] for d in (1.5, -1.5))
        return one - two

    usual = float(np.median(step(np.linspace(-half, half, 40))))
    piece = 12.0

    def go(way: float) -> float:
        far = half
        while far < 2 * h:
            x, y = middle + way * (far + piece) * along
            if not (3 <= x < w - 4 and 3 <= y < h - 4):
                break
            if float(np.mean(step(way * np.linspace(far, far + piece, 12)))) * np.sign(usual) < 0.5 * abs(usual):
                break
            far += piece
        return far

    return middle - go(-1.0) * along, middle + go(1.0) * along


def _moved(a, b, side, by) -> list[tuple[float, float]]:
    return [(float(p[0] + d * side[0]), float(p[1] + d * side[1])) for p, d in zip((a, b), by)]


def far_width(marks, K: np.ndarray, tilt_deg: float, baseline_m: float, post_m: float) -> list[float]:
    """How wide the far post should look at each mark, in pixels, from how far away it is."""
    out = []
    for m in marks[:2]:
        down = math.atan2(float(m[1]) - K[1, 2], K[1, 1])      # below the middle of the picture
        up = math.radians(tilt_deg) - down
        depth = baseline_m / max(math.cos(up), 0.1) * math.cos(down)
        out.append(float(K[0, 0]) * post_m / depth)
    return out


def snap_all(frames, clicks, Ks, tilt_deg: float, baseline_m: float, post_m: float) -> int:
    """Move every mark in `clicks` that can be moved. Returns how many of the four posts were found."""
    found = 0
    for frame, K, side in zip(frames, Ks, "lr"):
        for post in ("far", "near"):
            marks = getattr(clicks, f"{post}_{side}")
            far = post == "far"
            width = far_width(marks, K, tilt_deg, baseline_m, post_m) if far else None
            better = snap_marks(frame, marks, far=far, width=width)
            if better is not None:
                clicks.set_exact(f"{post}_{side}", better)
                found += 1
    return found
