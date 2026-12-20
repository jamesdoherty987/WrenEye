"""
Snap tracked ball boxes onto the ball's real outline.

YOLO boxes run loose and motion-only boxes can sit half a ball off-centre.
Stereo depth depends on the exact centre, so fit a circle to the image edge
and use its centre and size instead.
"""

from __future__ import annotations

import cv2
import numpy as np

_ANGLES = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
_COS, _SIN = np.cos(_ANGLES), np.sin(_ANGLES)

EDGE_MIN = 2.5        # grey levels / px (on the half-size patch) that count as edge
EDGE_CAP = 12.0       # stops a hard background edge outvoting the soft ball edge
SUPPORT_YOLO = 0.55   # share of the visible outline that must be edge
SUPPORT_MOTION = 0.7  # motion-only boxes must look clearly round
VISIBLE_MIN = 0.45    # share of the outline inside the image
MOTION_CONF = 0.05    # up to this a box came from motion, not the model
OVERSIZE = 2.0        # × the biggest fitted ball → a person, not the ball


def _score(gx, gy, cx, cy, r):
    """Edge strength and support for a batch of circles."""
    h, w = gx.shape
    xs = np.rint(cx[:, None] + r[:, None] * _COS).astype(np.int32)
    ys = np.rint(cy[:, None] + r[:, None] * _SIN).astype(np.int32)
    ok = (xs >= 1) & (ys >= 1) & (xs < w - 1) & (ys < h - 1)
    xs, ys = np.clip(xs, 0, w - 1), np.clip(ys, 0, h - 1)
    edge = np.abs(gx[ys, xs] * _COS + gy[ys, xs] * _SIN) * ok
    seen = np.maximum(ok.sum(axis=1), 1)
    strength = np.minimum(edge, EDGE_CAP).sum(axis=1) / seen
    support = (edge > EDGE_MIN).sum(axis=1) / seen
    visible = ok.mean(axis=1)
    return np.where(visible >= VISIBLE_MIN, strength * support, 0.0), support


def fit_circle(
    frame: np.ndarray,
    cx: float,
    cy: float,
    r0: float,
    *,
    reach: float,
    r_range: tuple[float, float],
    support_min: float,
) -> tuple[float, float, float] | None:
    """Best (cx, cy, r) within reach·r0 of the start, or None if not ball-like."""
    if r0 < 6.0:
        return None
    half = int(r0 * (1.0 + reach) * max(1.0, r_range[1])) + 6
    x0, y0 = max(0, int(cx) - half), max(0, int(cy) - half)
    patch = frame[y0:int(cy) + half, x0:int(cx) + half]
    if min(patch.shape[:2]) < 12:
        return None
    grey = patch if patch.ndim == 2 else cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    k = 0.5 if r0 > 24 else 1.0  # half-size is plenty for a 50 px ball
    if k != 1.0:
        grey = cv2.resize(grey, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    grey = cv2.GaussianBlur(grey, (5, 5), 0)
    gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3) / 8.0

    r_k = r0 * k
    best = np.array([(cx - x0) * k, (cy - y0) * k, r_k])
    span, dr = reach * r_k, 0.5 * (r_range[1] - r_range[0]) * r_k
    best[2] = r_k * 0.5 * (r_range[0] + r_range[1])
    support = 0.0
    for n in (11, 7, 7):  # coarse → fine
        off = np.linspace(-span, span, n)
        gr = np.linspace(-dr, dr, n)
        ox, oy, orr = (a.ravel() for a in np.meshgrid(off, off, gr))
        cand = best + np.stack([ox, oy, orr], axis=1)
        score, sup = _score(gx, gy, cand[:, 0], cand[:, 1], cand[:, 2])
        i = int(np.argmax(score))
        best, support = cand[i], float(sup[i])
        span, dr = span * 2.0 / (n - 1), dr * 2.0 / (n - 1)
    if support < support_min:
        return None
    return best[0] / k + x0, best[1] / k + y0, best[2] / k


def _box_radius(det) -> float:
    b = det[3]
    # The longer side survives clipping at the image border
    return 0.5 * max(float(b[2] - b[0]), float(b[3] - b[1]))


def _as_det(det, fit):
    cx, cy, r = fit
    box = np.array([cx - r, cy - r, cx + r, cy + r], dtype=np.float64)
    return (float(cx), float(cy), float(det[2]), box)


def refine_track(dets: list, frames: list[np.ndarray]) -> list:
    """
    Tighten one camera's boxes. Model boxes that don't fit are kept as they
    are unless far bigger than the ball; motion-only boxes that don't fit are dropped (hands, shadows, nothing).
    """
    out = list(dets)
    radius: dict[int, float] = {}
    for i, det in enumerate(dets):
        if det is None or float(det[2]) <= MOTION_CONF:
            continue
        fit = fit_circle(
            frames[i], float(det[0]), float(det[1]), _box_radius(det),
            reach=0.35, r_range=(0.7, 1.15), support_min=SUPPORT_YOLO,
        )
        if fit is not None:
            out[i] = _as_det(det, fit)
            radius[i] = fit[2]
    for i, det in enumerate(dets):
        if det is None or i in radius:
            continue
        if float(det[2]) > MOTION_CONF:
            if radius and _box_radius(det) > OVERSIZE * max(radius.values()):
                out[i] = None
            continue
        # Size can't jump between frames — trust the nearest model fit
        near = min(radius, key=lambda j: abs(j - i), default=None)
        r0 = radius[near] if near is not None else _box_radius(det)
        fit = fit_circle(
            frames[i], float(det[0]), float(det[1]), r0,
            reach=1.0, r_range=(0.8, 1.25), support_min=SUPPORT_MOTION,
        )
        out[i] = None if fit is None else _as_det(det, fit)
    return out
