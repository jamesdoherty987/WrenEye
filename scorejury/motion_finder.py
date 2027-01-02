"""
Finding the ball by its movement alone, for finished clips.

The cameras don't move and mostly see sky, so whatever differs from the usual
picture and is round enough may be the ball. It stands in for the trained model
where there isn't one: demo clips and test shots. It isn't used on live cameras,
where a bird would set it off.
"""

from __future__ import annotations

from statistics import NormalDist
from typing import Sequence

import cv2
import numpy as np

from scorejury import stereo_plane_calib as plane
from scorejury.flight_fit import Goal, focal_px, one_ball

STEP = 4                 # background maths runs on every 4th pixel's worth of noise
SPAN_S = 1.6             # how far around a frame its background is taken from
MIN_SIDE = 5.0
MAX_BLOBS = 6
BLUR_PX = 1.6            # how soft an edge is: the lens, the video and the smoothing below


def _grey(frame: np.ndarray) -> np.ndarray:
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


class MotionFinder:
    """`boxes(side, i)`: likely balls in frame i, best first, as (cx, cy, conf, xyxy)."""

    def __init__(self, frames_l: Sequence[np.ndarray], frames_r: Sequence[np.ndarray], fps: float = 30.0) -> None:
        self._fps = fps
        self._wh = frames_l[0].shape[1::-1]
        self._found = [self._scan(frames, fps) for frames in (frames_l, frames_r)]

    def boxes(self, side: int, i: int) -> list:
        return self._found[side][i]

    def _scan(self, frames: Sequence[np.ndarray], fps: float) -> list[list]:
        n = len(frames)
        if n < 3:
            return [[] for _ in range(n)]
        greys = np.stack([_grey(f) for f in frames])
        # A usual picture for each stretch of the clip: the middle value of frames spread around it
        reach = max(4, round(SPAN_S * fps / 2))
        block = max(4, reach // 2)
        out: list[list] = []
        for start in range(0, n, block):
            mid = start + block // 2
            lo, hi = max(0, min(mid - reach, n - 2 * reach)), min(n, max(mid + reach, 2 * reach))
            pick = np.unique(np.linspace(lo, hi - 1, 15).round().astype(int))
            usual = np.median(greys[pick], axis=0).astype(np.float32)
            for i in range(start, min(n, start + block)):
                out.append(self._blobs(greys[i], usual))
        return out

    def _blobs(self, grey: np.ndarray, usual: np.ndarray) -> list:
        g = grey.astype(np.float32)
        # The whole picture may be brighter or darker (flicker, exposure)
        ref = float(np.median(usual[::STEP, ::STEP])) + 1.0
        gain = (float(np.median(g[::STEP, ::STEP])) + 1.0) / ref
        diff = cv2.GaussianBlur(np.abs(g - usual * gain), (0, 0), 1.3)
        noise = float(np.median(diff[::STEP, ::STEP]))
        level = max(3.5, 5.5 * noise)
        mask = (diff > level).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        found = []
        h, w = grey.shape
        for n in range(1, count):
            x, y, bw, bh, area = (int(v) for v in stats[n])
            if min(bw, bh) < MIN_SIDE or bw * bh > 0.10 * w * h:
                continue
            at_edge = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
            aspect = max(bw, bh) / min(bw, bh)
            fill = area / (bw * bh)
            if fill < 0.45 or aspect > (4.0 if at_edge else 2.6):
                continue
            strong = float(diff[y:y + bh, x:x + bw].max()) / level
            # Round (a disc fills 79% of its box), solid and clear of the noise
            conf = min(1.0, strong / 4) * (1 - min(1.0, abs(fill - 0.79) / 0.6)) / aspect ** 0.5
            cut = min(self._spill(diff[y:y + bh, x:x + bw], labels[y:y + bh, x:x + bw] == n, level), 0.25 * min(bw, bh))
            # Nothing spills over the edge of the picture
            x0, y0 = x + cut * (x > 1), y + cut * (y > 1)
            x1, y1 = x + bw - cut * (x + bw < w - 1), y + bh - cut * (y + bh < h - 1)
            found.append((
                (x0 + x1) / 2, (y0 + y1) / 2, float(np.clip(conf, 0.10, 0.95)),
                np.array([x0, y0, x1, y1], dtype=np.float64),
            ))
        found.sort(key=lambda d: d[2], reverse=True)
        return found[:MAX_BLOBS]


    @staticmethod
    def _spill(diff: np.ndarray, blob: np.ndarray, level: float) -> float:
        """
        How far a blob reaches past the ball's own edge. It is cut just above
        the noise, out where the blur ends; the real edge is where the
        difference is half its full height. Distance comes from the size, so it counts.
        """
        share = level / max(level, float(np.percentile(diff[blob], 80)))
        return BLUR_PX * NormalDist().inv_cdf(1.0 - float(np.clip(share, 0.02, 0.5)))

    # ── Which mover is the ball ──────────────────────────────────────────

    def keep_ball(self, P1, P2, pos_l, pos_r, radius: float) -> None:
        """
        Drop everything that doesn't move and measure like one ball: birds,
        rain, posts rocking in the wind. Needs to know where the cameras are.
        """
        rig = _Rig(P1, P2, pos_l, pos_r, radius, self._fps, self._wh)
        paths = [_link(found) for found in self._found]
        best: tuple[float, list] | None = None
        for a in paths[0]:
            for b in paths[1]:
                if (score := rig.pair_score(a, b)) and (best is None or score > best[0]):
                    best = (score, [a, b])
        if best is None:  # only one camera could see it
            for side in (0, 1):
                for a in paths[side]:
                    if (score := rig.lone_score(side, a)) and (best is None or score > best[0]):
                        best = (score, [a, {}] if side == 0 else [{}, a])
        chosen = best[1] if best else [{}, {}]
        if best and all(chosen):
            # The same flight can be in pieces, where a post or the edge cut it
            rest = [[p for p in ps if p is not c] for ps, c in zip(paths, chosen)]
            for side in (0, 1):
                for piece in sorted(rest[side], key=len, reverse=True):
                    if not (piece.keys() & chosen[side].keys()) and rig.pair_score(
                        *((piece, chosen[1]) if side == 0 else (chosen[0], piece))
                    ):
                        chosen[side] = {**chosen[side], **piece}
        self._found = [
            [[c[i]] if i in c else [] for i in range(len(found))]
            for found, c in zip(self._found, chosen)
        ]


def _link(found: list[list]) -> list[dict[int, tuple]]:
    """Join blobs from picture to picture into paths, {picture: box}."""
    live: list[dict[int, tuple]] = []
    done: list[dict[int, tuple]] = []
    for i, boxes in enumerate(found):
        still = []
        for p in live:
            (still if i - max(p) <= 4 else done).append(p)
        live = still
        pairs = []
        for k, p in enumerate(live):
            seen = sorted(p)
            j, (x, y, _, b) = seen[-1], p[seen[-1]]
            size = max(b[2] - b[0], b[3] - b[1])
            if len(seen) > 1:
                h = seen[-2]
                step = np.array([x - p[h][0], y - p[h][1]]) / (j - h)
                want, room = np.array([x, y]) + step * (i - j), 14 + 0.45 * float(np.hypot(*step)) * (i - j) + 0.3 * size
            else:
                want, room = np.array([x, y]), 40 + 5.0 * size
            for m, d in enumerate(boxes):
                away = float(np.hypot(d[0] - want[0], d[1] - want[1]))
                other = max(d[3][2] - d[3][0], d[3][3] - d[3][1])
                if away <= room and 0.4 < other / size < 2.5:
                    pairs.append((away / room - 0.05 * min(len(seen), 10), k, m))
        used_p, used_b = set(), set()
        for _, k, m in sorted(pairs):
            if k not in used_p and m not in used_b:
                live[k][i] = boxes[m]
                used_p.add(k)
                used_b.add(m)
        live += [{i: d} for m, d in enumerate(boxes) if m not in used_b]
    return [p for p in done + live if len(p) >= 3]


class _Rig:
    """Tells whether paths seen by the cameras could be one ball."""

    def __init__(self, P1, P2, pos_l, pos_r, radius: float, fps: float, wh: tuple[int, int]) -> None:
        self.P = [np.asarray(P, dtype=float) for P in (P1, P2)]
        self.pos = [np.asarray(p, dtype=float) for p in (pos_l, pos_r)]
        self.radius, self.fps, self.wh = radius, fps, wh

    def _size_off(self, side: int, box: tuple, xyz: np.ndarray) -> float:
        """How many times too big or small the box is for a ball there, as a log."""
        P = self.P[side]
        w = float(P[2, :3] @ xyz + P[2, 3])
        if w <= 0:
            return 9.0
        b = box[3]
        # The short side: blur stretches a fast ball along its path
        got = max(2.0, 0.5 * min(b[2] - b[0], b[3] - b[1]))
        return float(np.log(got / (focal_px(P) * self.radius / w)))

    def pair_score(self, a: dict, b: dict) -> float:
        both = sorted(a.keys() & b.keys())
        if len(both) < 3:
            return 0.0
        uv = [np.array([[p[i][0], p[i][1]] for i in both], dtype=float) for p in (a, b)]
        X = cv2.triangulatePoints(self.P[0], self.P[1], uv[0].T, uv[1].T)
        if np.any(np.abs(X[3]) < 1e-9):
            return 0.0
        X = (X[:3] / X[3]).T
        miss, size = [], []
        for side, path in enumerate((a, b)):
            q = np.hstack([X, np.ones((len(X), 1))]) @ self.P[side].T
            miss.append(np.hypot(*(q[:, :2] / q[:, 2:] - uv[side]).T))
            size += [self._size_off(side, path[i], x) for i, x in zip(both, X)]
        off, big = float(np.median(miss)), float(np.median(size))
        speed = float(np.linalg.norm(X[-1] - X[0])) * self.fps / (both[-1] - both[0])
        if off > 12 or abs(big) > 0.5 or not 2.5 < speed < 70:
            return 0.0
        fall = 1.0
        if len(both) >= 10:
            # A kicked ball falls; a bird holds its height
            t = (np.array(both) - both[0]) / self.fps
            drop = 2 * float(np.polyfit(t, X[:, 1], 2)[0])
            fall = 1.0 if -30 < drop < -3 else 0.25
        # Coming in from the field counts for more than going any other way
        inward = 1.0 if X[0, 2] > X[-1, 2] else 0.6
        return len(both) ** 0.5 * fall * inward * float(np.exp(-off / 8 - 2 * abs(big)))

    def lone_score(self, side: int, a: dict) -> float:
        goal = Goal(abs(float(self.pos[side][0])), float(plane.POST_WIDTH_M), self.radius)
        path = one_ball(side, [a.get(i) for i in range(max(a) + 1)], self.P[side], goal, fps=self.fps, wh=self.wh)
        if path is None:
            return 0.0
        size = [self._size_off(side, a[i], xyz) for i, xyz in path.items()]
        return len(a) ** 0.5 if abs(float(np.median(size))) < 0.35 else 0.0


class ReadyBoxes:
    """Gives the tracker boxes that are already worked out, in place of the model."""

    n_run = 0

    def __init__(self, finder: MotionFinder) -> None:
        self._finder = finder

    def get(self, i: int) -> tuple[list, list]:
        return list(self._finder.boxes(0, i)), list(self._finder.boxes(1, i))

    def near(self, side: int, i: int, *, prediction=None, search_radius: float = 0.0) -> list:
        return []  # get() already looked everywhere
