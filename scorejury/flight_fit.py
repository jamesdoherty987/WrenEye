"""
The flight that best explains everything both cameras saw of a shot.

Every sighting is a direction from one camera. A kicked ball obeys gravity, air
drag and a little swerve, and may come off a post once, so one flight has to
pass through all of them. That uses pictures where only one camera had the ball,
irons out a box that is a few pixels off, and shows a rebound as a rebound.

The fit also says how sure it is. The call is made by trying many flights within
that doubt and counting how many are a point, a wide or off the post.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G = 9.81
DRAG, DRAG_SIGMA = 0.010, 0.006     # 1/m: how fast air slows the ball
SWERVE_SIGMA = (2.0, 1.0, 1.0)      # m/s²: spin and wind, sideways, up, and along the pitch
SIZE_SIGMA = 0.12                   # a box is wrong the same way in every picture
EDGE_PX = 4.0
PIXEL_SIGMA = 1.2                   # how far off the middle of a box is ...
SHARE_SIGMA = 0.03                  # ... plus this share of the ball's radius
RIG_SIGMA_M = 0.012                 # the goal is never quite the size it should be
MARK_PX = 1.5                       # how far off a tap on a post usually is, and ...
# ... how far each pixel of that turns a camera, in pixels: nodding, panning and rolling, the last two together
TURN_PX = (4.0, 1.45, 2.85)
PAN_ROLL = 0.85
MIN_SIGHTS = 6
WINDOWS_S = (0.8, 0.4, 0.22)        # how much of the clip around the line to explain
REACH_S = 0.12                      # how far past the last sighting the line may be
GOOD_FIT = 4.0                      # mean squared miss, in units of the doubt
SUSPECT_FIT = 1.6                   # above this, see if it came off something
BREAK_GAIN = 25.0                   # what a rebound must explain to be believed
BREAK_KICK = 1.5                    # m/s: anything less isn't a rebound
WELL_PLACED_M = 0.10                # known to within this: always make the nearest call
SURE = 0.97                         # otherwise only a call this likely is made
SAMPLES = 400
MISS_RATE = 0.35                    # how often a finder loses a ball in plain view
CLEAR_M = 0.06


@dataclass(frozen=True)
class Goal:
    half: float
    post_w: float
    radius: float

    def side_of(self, x: np.ndarray) -> np.ndarray:
        """0 point, 1 wide, 2 off the post."""
        x = np.abs(x)
        return np.where(x + self.radius <= self.half, 0, np.where(x - self.radius >= self.half + self.post_w, 1, 2))


@dataclass
class Verdict:
    call: str                   # goal | wide | post | no_cross | "" when it can't tell
    chance: float               # that the call is right, 0..1
    cross: tuple[float, float] | None
    sigma: float                # doubt in x at the line, metres
    frame: float | None         # when it got there, in pictures
    path: dict[int, tuple[float, float, float]]
    hit_post: bool = False
    fit: float = 0.0
    both: int = 0               # pictures where both cameras helped
    speed: float | None = None  # at the line, m/s

    def confidence(self) -> float:
        """0..100 for the call shown. Never certain: the posts were marked by hand."""
        if not self.call:
            return 0.0
        # A flight that only just fits is worth less than the odds within it say
        return round(100.0 * min(0.99, self.chance) * (1.0 if self.fit < 2.0 else 0.9))

    def reason(self) -> str:
        if not self.call:
            return "not seen well enough to call"
        if self.hit_post and self.cross is None:
            return "came back off a post"
        eyes = "both cameras" if self.both >= 4 else "mostly one camera"
        return eyes if self.cross is None else f"{eyes}, crossing within {max(1.0, 200 * self.sigma):.0f} cm"

    def note(self) -> str:
        where = "" if self.cross is None else f" X={self.cross[0]:+.3f}±{self.sigma:.3f}"
        return f"{self.call or 'no call'} {self.chance:.0%}{where}{' off a post' if self.hit_post else ''} fit {self.fit:.1f}"


def focal_px(P: np.ndarray) -> float:
    """The lens, in pixels, out of a camera's 3 × 4 matrix."""
    return float(np.linalg.norm(P[0, :3] - (P[0, :3] @ P[2, :3]) * P[2, :3]))


def lens_at(P: np.ndarray) -> np.ndarray:
    """Where a camera stands, out of its matrix."""
    return -np.linalg.solve(P[:, :3], P[:, 3])


def visible(P: np.ndarray, pos: np.ndarray, xyz: np.ndarray, wh, goal: Goal, post_top: float = math.inf) -> np.ndarray:
    """Whether the whole ball is in the picture and clear of the post beside the camera. xyz is ... × 3."""
    xyz = np.asarray(xyz, dtype=float)
    u, v, w = np.moveaxis(xyz @ P[:, :3].T + P[:, 3], -1, 0)
    ahead = w > 0.05
    w = np.where(ahead, w, 1.0)
    r = 0.9 * goal.radius * focal_px(P) / w
    inside = ahead & (u / w > r) & (u / w < wh[0] - r) & (v / w > r) & (v / w < wh[1] - r)
    post = np.array([math.copysign(goal.half + 0.5 * goal.post_w, pos[0]) - pos[0], -pos[2]])
    bx, bz = xyz[..., 0] - pos[0], xyz[..., 2] - pos[2]
    away = np.maximum(np.hypot(bx, bz), 1e-6)
    along = (post[0] * bx + post[1] * bz) / away
    clear = np.abs(post[0] * bz - post[1] * bx) / away > 0.5 * goal.post_w
    over = pos[1] + (xyz[..., 1] - pos[1]) * along / away > post_top
    return inside & (clear | (along <= 0) | (along >= away) | over)


def _jitter(track: np.ndarray) -> float:
    """How much the boxes jump about from picture to picture (frame, u, v), in pixels. One bounce doesn't count."""
    if len(track) < 9:
        return 0.0
    next_to = np.all(np.stack([np.diff(track[k:len(track) - 3 + k + 1, 0]) == 1 for k in range(3)]), axis=0)
    if next_to.sum() < 6:
        return 0.0
    # A smooth flight leaves nothing in third differences, so what's there is the finder's
    return float(np.median(np.abs(np.diff(track[:, 1:], n=3, axis=0)[next_to]))) / 0.6745 / math.sqrt(20.0)


class _Sights:
    """What both cameras saw, one row a sighting."""

    def __init__(self, dets, Ps, poss, goal: Goal, fps: float, wh, mark_px: float) -> None:
        self.mark_px = mark_px
        rows = []
        for cam, side in enumerate(dets):
            for i, d in enumerate(side):
                if d is None or float(d[2]) <= 0.02:
                    continue
                x0, y0, x1, y1 = (float(c) for c in d[3][:4])
                # The edge of the picture cuts the ball, which moves its middle
                if x0 > EDGE_PX and y0 > EDGE_PX and x1 < wh[0] - EDGE_PX and y1 < wh[1] - EDGE_PX:
                    # Blur stretches a box along its path, so go by the short side
                    short, long = sorted((0.5 * (x1 - x0), 0.5 * (y1 - y0)))
                    rows.append((i, cam, float(d[0]), float(d[1]), max(1.0, short), long - short))
        self.n = len(rows)
        if not rows:
            return
        a = np.array(rows)
        self.frame, self.cam = a[:, 0].astype(int), a[:, 1].astype(int)
        self.t = a[:, 0] / fps
        self.ray, self.pos, self.axes = np.empty((self.n, 3)), np.empty((self.n, 3)), np.empty((2, 3, 3))
        self.focal, self.by_size = np.empty(self.n), np.empty(self.n)
        for cam, (P, pos) in enumerate(zip(Ps, poss)):
            k = self.cam == cam
            d = np.linalg.solve(P[:, :3], np.vstack([a[k, 2], a[k, 3], np.ones(k.sum())])).T
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            d *= np.sign(d @ P[2, :3])[:, None]
            self.ray[k], self.pos[k], self.focal[k] = d, pos, focal_px(P)
            # Which way each axis of the camera points, to turn it about
            right, ahead = P[0, :3] - (P[0, :3] @ P[2, :3]) * P[2, :3], P[2, :3]
            right = right / np.linalg.norm(right)
            self.axes[cam] = right, np.cross(ahead, right) * np.sign(np.linalg.det(P[:, :3])), ahead
            self.by_size[k] = focal_px(P) * goal.radius / a[k, 4] / np.maximum(d @ P[2, :3], 0.2)
        helper = np.where(np.abs(self.ray[:, [1]]) < 0.9, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]])
        e1 = np.cross(self.ray, helper)
        self.e1 = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
        self.e2 = np.cross(self.ray, self.e1)
        jitter = np.array([_jitter(a[self.cam == c][:, [0, 2, 3]]) for c in (0, 1)])[self.cam]
        self.px = np.hypot(np.maximum(PIXEL_SIGMA, jitter), SHARE_SIGMA * a[:, 4])
        # A box that isn't square is blurred, or the post hides part of the ball: the middle may be off by that much
        self.px = np.hypot(self.px, np.maximum(0.0, a[:, 5] - 0.1 * a[:, 4]))

    def only(self, keep: np.ndarray) -> "_Sights":
        s = object.__new__(_Sights)
        s.n, s.axes, s.mark_px = int(keep.sum()), self.axes, self.mark_px
        for name in ("frame", "cam", "t", "ray", "pos", "focal", "by_size", "e1", "e2", "px"):
            setattr(s, name, getattr(self, name)[keep])
        return s


@dataclass
class _Fit:
    t0: float
    broke: bool
    sol: np.ndarray
    cov: np.ndarray
    cost: float
    mean_sq: float
    ends: tuple[float, float]
    drag_tables: tuple

    def basis(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _basis(np.asarray(t, dtype=float) - self.t0, self.broke, self.drag_tables)

    def at(self, t) -> np.ndarray:
        B, g = self.basis(np.atleast_1d(t))
        return B @ self.sol + g


# Where each part of the solution sits: position, speed before and after, drag, swerve before and after
def _basis(t: np.ndarray, broke: bool, tables) -> tuple[np.ndarray, np.ndarray]:
    """position(t) = B @ solution + g, with t counted from the anchor (or the rebound)."""
    n, I = len(t), np.eye(3)
    B = np.zeros((n, 3, 16 if broke else 10))
    B[:, :, :3] = I
    half_t2 = 0.5 * t * t
    late = (t > 0) if broke else np.zeros(n, dtype=bool)
    v_at = np.where(late, 6, 3)
    drag_at, c1 = (9, 10) if broke else (6, 7)
    c_at = np.where(late, 13, c1)
    rows = np.arange(n)
    for k in range(3):
        B[rows, k, v_at + k] = t
        B[rows, k, c_at + k] = half_t2
        if tables is not None:
            grid, before, after = tables
            B[:, k, drag_at] = np.where(late, np.interp(t, grid, after[:, k]), np.interp(t, grid, before[:, k]))
    g = np.zeros((n, 3))
    g[:, 1] = -G * half_t2
    return B, g


def _dragged(grid: np.ndarray, v0: np.ndarray, drag: float, swerve: np.ndarray) -> np.ndarray:
    """How far drag of 1/m would move the ball by each time in grid, given how fast it goes."""
    dt = grid[1] - grid[0]
    zero = int(np.argmin(np.abs(grid)))
    pull = swerve + np.array([0.0, -G, 0.0])
    slowed = np.zeros((len(grid), 3))
    for _ in range(3):
        v = v0 + pull * grid[:, None] + drag * slowed
        a = -np.linalg.norm(v, axis=1, keepdims=True) * v
        slowed = np.vstack([np.zeros(3), np.cumsum(0.5 * (a[1:] + a[:-1]) * dt, axis=0)])
        slowed -= slowed[zero]
    moved = np.vstack([np.zeros(3), np.cumsum(0.5 * (slowed[1:] + slowed[:-1]) * dt, axis=0)])
    return moved - moved[zero]


def _turn_prior(mark_px: float, focal: float) -> np.ndarray:
    nod, pan, roll = (max(0.05, mark_px) * t / focal for t in TURN_PX)
    both = PAN_ROLL * pan * roll
    return np.linalg.inv(np.array([[nod**2, 0, 0], [0, pan**2, both], [0, both, roll**2]]))


def _solve(s: _Sights, t0: float, broke: bool, touch=None, rounds: int = 7) -> _Fit | None:
    """
    Least squares for the flight. touch is (middle, doubt) of where a rebound happened, each x, y, z.
    """
    t = s.t - t0
    K = 16 if broke else 10
    # After the flight itself, how far each camera is turned from where its marks say
    prior, want = np.zeros((K + 6, K + 6)), np.zeros(K + 6)
    prior[K:K + 3, K:K + 3] = prior[K + 3:, K + 3:] = _turn_prior(s.mark_px, float(s.focal[0]))
    turn = np.zeros((s.n, 3, 6))       # how a turn moves each sighting's direction
    for c in (0, 1):
        for j in range(3):
            k = s.cam == c
            turn[k, :, 3 * c + j] = np.cross(s.axes[c, j], s.ray[k])
    drag_at = 9 if broke else 6

    def lean(k: int, middle: float, doubt: float) -> None:
        prior[k, k] += 1.0 / doubt**2
        want[k] += middle / doubt**2

    lean(drag_at, DRAG, DRAG_SIGMA)
    for c in (10, 13) if broke else (7,):
        for k in range(3):
            lean(c + k, 0.0, SWERVE_SIGMA[k])
    for c in (3, 6) if broke else (3,):
        for k in range(3):
            lean(c + k, 0.0, 40.0)
    if touch is not None:
        for k in range(3):
            lean(k, touch[0][k], touch[1][k])

    lo, hi = float(t.min()) - REACH_S - 0.05, float(t.max()) + REACH_S + 0.05
    grid = np.linspace(min(lo, -0.02), max(hi, 0.02), 90)
    grid -= grid[int(np.argmin(np.abs(grid)))]     # a point exactly on the anchor
    seen_by = np.bincount(s.cam, minlength=2)
    size_w = 1.0 / (SIZE_SIGMA * s.by_size * np.sqrt(seen_by[s.cam]))
    far = np.array([np.median(s.by_size[s.cam == c]) if seen_by[c] else 1.0 for c in (0, 1)])[s.cam]
    trust, tables, sol, cov, off = np.ones(s.n), None, None, None, None
    a1 = a2 = np.zeros(s.n)
    for _ in range(rounds):
        B, g = _basis(t, broke, tables)
        rel = s.pos - g
        across = trust * s.focal / (s.px * far)
        # Missing sideways by an angle, not by metres: else noise pulls the ball towards the lens
        f1, f2 = s.e1 - a1[:, None] * s.ray, s.e2 - a2[:, None] * s.ray
        T1, T2 = (-np.einsum("nk,nkj->nj", e, turn) * far[:, None] for e in (s.e1, s.e2))
        A = np.concatenate([
            np.hstack([np.einsum("nk,nkj->nj", f1, B), T1]) * across[:, None],
            np.hstack([np.einsum("nk,nkj->nj", f2, B), T2]) * across[:, None],
            np.hstack([np.einsum("nk,nkj->nj", s.ray, B), np.zeros((s.n, 6))]) * (trust * size_w)[:, None],
        ])
        b = np.concatenate([
            (np.sum(f1 * rel, axis=1) - a1 * far) * across, (np.sum(f2 * rel, axis=1) - a2 * far) * across,
            (s.by_size + np.sum(s.ray * rel, axis=1)) * trust * size_w,
        ])
        try:
            cov = np.linalg.inv(A.T @ A + prior)
        except np.linalg.LinAlgError:
            return None
        sol = cov @ (A.T @ b + want)
        out = B @ sol[:K] - rel
        far = np.maximum(np.sum(out * s.ray, axis=1), 0.3)
        a1, a2 = np.sum(out * s.e1, axis=1) / far, np.sum(out * s.e2, axis=1) / far
        d1, d2 = (np.einsum("nk,nkj,j->n", e, turn, sol[K:]) for e in (s.e1, s.e2))
        off = s.focal * np.hypot(a1 - d1, a2 - d2) / s.px
        a1, a2 = np.clip(a1, -0.1, 0.1), np.clip(a2, -0.1, 0.1)
        trust = 1.0 / np.maximum(1.0, off / 2.5)
        k = float(np.clip(sol[drag_at], 0.0, 0.03))
        before = _dragged(grid, sol[3:6], k, sol[10:13] if broke else sol[7:10])
        tables = (grid, before, _dragged(grid, sol[6:9], k, sol[13:16]) if broke else before)
    if not np.all(np.isfinite(sol)):
        return None
    miss = np.minimum(off, 8.0) ** 2
    lean_cost = float(sol @ prior @ sol - 2 * want @ sol + sum(w * w / prior[i, i] for i, w in enumerate(want) if prior[i, i]))
    cost = float(miss.sum()) + lean_cost
    return _Fit(t0, broke, sol[:K], cov[:K, :K], cost, cost / max(1.0, 2.0 * s.n - 6.0), (float(s.t.min()), float(s.t.max())), tables)


def _rebound(s: _Sights, plain: _Fit, goal: Goal, fps: float) -> tuple[_Fit, bool] | None:
    """The best flight with one bounce in it: (flight, whether it was off a post)."""
    frames = np.unique(s.frame)
    if len(frames) < 5:
        return None
    contact = 0.5 * goal.post_w + goal.radius
    post_x = goal.half + 0.5 * goal.post_w
    wide_y = 30.0 * max(0.2, goal.half / 3.25)
    spots = [
        (((side * post_x, 0.0, 0.5 * contact), (0.7 * contact, wide_y, 0.5 * contact)), True, 0.0) for side in (-1, 1)
    ] + [(((0.0, 0.0, 0.0), (20.0, 30.0, 30.0)), False, 30.0)]
    settled = (frames[-3] + frames[-2]) / 2.0 / fps
    best: tuple[float, _Fit, bool] | None = None

    def consider(times, choice, rounds) -> None:
        nonlocal best
        for spot, on_post, price in choice:
            for tb in times:
                if not on_post and tb > settled:
                    continue
                fit = _solve(s, float(tb), True, spot, rounds)
                if fit is not None and (best is None or fit.cost + price < best[0]):
                    best = (fit.cost + price, fit, on_post)

    # Off a post, one picture of it coming back is enough: it can't be anywhere else
    inner = (frames[1:-1] + frames[2:]) / 2.0 / fps
    step = max(1, len(inner) // 14)
    consider(inner[::step], spots, 3)
    if best is None:
        return None
    # Closer and closer: a hard ball goes 25 cm in half a picture
    same = [c for c in spots if c[1] == best[2]]
    for reach, pace, rounds in ((step, 0.5, 4), (0.5, 0.125, 7)):
        around = best[1].t0 + np.arange(-reach, reach + 0.01, pace) / fps
        best = None
        consider([t for t in around if inner[0] - 1 / fps <= t <= inner[-1] + 1 / fps], same, rounds)
        if best is None:
            return None
    price, fit, on_post = best
    kick = float(np.linalg.norm(fit.sol[6:9] - fit.sol[3:6]))
    if price > plain.cost - BREAK_GAIN or price > 0.6 * plain.cost or kick < BREAK_KICK:
        return None
    return fit, on_post


def _came_off_post(fit: _Fit, goal: Goal) -> bool:
    """First seen going back out, from where a post stands: it was hit just before."""
    t = fit.ends[0] - np.arange(0.0, REACH_S, 0.002)
    p = fit.at(t)
    k = int(np.argmin(np.abs(p[:, 2] - goal.radius)))
    if abs(p[k, 2] - goal.radius) > goal.radius:
        return False
    B, _ = fit.basis(t[k:k + 1])
    doubt = math.sqrt(max(0.0, float(B[0, 0] @ fit.cov @ B[0, 0])))
    return abs(abs(p[k, 0]) - goal.half - 0.5 * goal.post_w) < 0.5 * goal.post_w + goal.radius + min(2 * doubt, goal.radius)


def _crossings(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every flight (columns), whether, at which step and how far into it the ball first comes in over the line."""
    step = (z[:-1] > 0) & (z[1:] <= 0)
    crossed, k = step.any(axis=0), step.argmax(axis=0)
    cols = np.arange(z.shape[1])
    a, b = z[k, cols], z[k + 1, cols]
    return crossed, k, np.where(crossed, a / np.where(crossed, a - b, 1.0), 0.0)


def judge(
    dets_l: list, dets_r: list, P1, P2, goal: Goal, *, fps: float, wh: tuple[float, float], mark_px: float = MARK_PX,
) -> Verdict | None:
    """
    What happened, or None when the sightings aren't one ball in flight. mark_px is how
    far off the marks on the posts may be: they say where the cameras point.
    """
    Ps = [np.asarray(P, dtype=float) for P in (P1, P2)]
    poss = [lens_at(P) for P in Ps]
    every = _Sights((dets_l, dets_r), Ps, poss, goal, fps, wh, mark_px)
    if every.n < MIN_SIGHTS:
        return None
    # Nearest the line, going by the ball's size
    z = every.pos[:, 2] + every.ray[:, 2] * every.by_size
    centre = float(np.median(every.t[np.argsort(np.abs(z))[:5]]))
    fit, hit, s = None, False, every
    for window in WINDOWS_S:
        s = every.only(np.abs(every.t - centre) <= window)
        if s.n < MIN_SIGHTS or np.ptp(s.t) < 0.05:
            break
        # Without a gap: what comes after one may be another ball
        times = np.unique(s.t)
        cuts = np.nonzero(np.diff(times) > 0.2)[0]
        if len(cuts):
            piece = np.split(times, cuts + 1)
            run = max(piece, key=len)
            s = s.only((s.t >= run[0]) & (s.t <= run[-1]))
            if s.n < MIN_SIGHTS:
                continue
        plain = _solve(s, float(np.median(s.t)), False)
        if plain is None:
            continue
        found, off_post = plain, False
        if plain.mean_sq > SUSPECT_FIT and (bounce := _rebound(s, plain, goal, fps)):
            found, off_post = bounce
        if fit is None or found.mean_sq < 0.7 * fit.mean_sq:
            fit, hit, used = found, off_post, s
        if fit.mean_sq <= GOOD_FIT:
            break
    if fit is None or fit.mean_sq > GOOD_FIT:
        return None
    s = used
    lone = len(np.unique(s.cam)) == 1

    # Every flight within the doubt, weighed by whether each camera saw what it should have
    grid = np.arange(fit.ends[0] - REACH_S, fit.ends[1] + REACH_S, 1 / 240)
    try:
        root = np.linalg.cholesky(fit.cov * max(1.0, fit.mean_sq) + 1e-12 * np.eye(len(fit.sol)))
    except np.linalg.LinAlgError:
        return None
    draws = np.random.default_rng(0).standard_normal((len(fit.sol), SAMPLES))
    draws[:, 0] = 0.0                                   # the best flight itself
    flights = fit.sol[:, None] + root @ draws
    B, g = fit.basis(grid)
    X = np.einsum("tkj,js->tks", B, flights) + g[:, :, None]            # time × xyz × flight
    crossed, k, part = _crossings(X[:, 2])
    cols = np.arange(SAMPLES)
    at = X[k, :, cols] + (X[np.minimum(k + 1, len(grid) - 1), :, cols] - X[k, :, cols]) * part[:, None]
    x, y = at[:, 0] + RIG_SIGMA_M * np.random.default_rng(1).standard_normal(SAMPLES), at[:, 1]
    x[0] = at[0, 0]

    weight = np.ones(SAMPLES)
    count = np.bincount(s.cam, minlength=2)
    if count.min() < 4:
        frames = np.arange(int(s.frame.min()), int(s.frame.max()) + 1)
        Bf, gf = fit.basis(frames / fps)
        spots = np.moveaxis(np.einsum("tkj,js->tks", Bf, flights) + gf[:, :, None], 1, 2)
        cam = int(count.argmin())
        empty = np.array([(dets_l, dets_r)[cam][i] is None for i in frames])
        should = visible(Ps[cam], poss[cam], spots[empty], wh, goal).sum(axis=0)
        weight = MISS_RATE ** np.minimum(should, 12)
        # What the other camera rules out can't leave only unlikely flights
        if weight.sum() < 0.02 * SAMPLES:
            return Verdict("", 0.0, None, 9.0, None, {}, fit=fit.mean_sq)
    weight /= weight.sum()

    last_z, last_v = X[-1, 2], X[-1, 2] - X[-2, 2]
    if not hit and X[0, 2, 0] < X[-1, 2, 0] and not crossed[0]:
        hit = _came_off_post(fit, goal)
    over = crossed & (y > -goal.radius)
    side = goal.side_of(x)
    away = ~crossed & (last_v >= 0)                     # came back, or never came near
    chances = {
        "goal": float(weight[over & (side == 0)].sum()),
        "wide": float(weight[over & (side == 1)].sum()),
        "post": float(weight[over & (side == 2)].sum()) + (float(weight[away].sum()) if hit else 0.0),
        "no_cross": float(weight[crossed & ~over].sum()) + (0.0 if hit else float(weight[away].sum())),
    }
    call = max(chances, key=chances.get)
    chance = chances[call]
    share = float(weight[over].sum())
    cross = when = speed = None
    sigma = 9.0
    if share > 0.5:
        w = weight * over / share
        mid = (float(w @ x), float(w @ y))
        sigma = math.sqrt(float(w @ (x - mid[0]) ** 2))
        cross = (float(at[0, 0]), float(at[0, 1])) if over[0] and not lone else mid
        when = float(w @ (grid[k] + part / 240)) * fps
        a, b = fit.at([when / fps - 0.01, when / fps + 0.01])
        speed = float(np.linalg.norm(b - a)) / 0.02
    ending = ~crossed & (last_z > 0) & (last_v < 0)     # still on its way when it was lost
    if float(weight[ending].sum()) > 0.5:
        return Verdict("", chance, None, sigma, None, {}, hit, fit.mean_sq)
    if call in ("goal", "wide") and cross is not None and sigma > WELL_PLACED_M:
        clear = (goal.half - abs(cross[0]) - goal.radius if call == "goal"
                 else abs(cross[0]) - goal.radius - goal.half - goal.post_w)
        if chance < SURE or clear < CLEAR_M:
            call = ""
    elif call == "post" and cross is not None and sigma > WELL_PLACED_M:
        call = ""
    elif chance < (SURE if lone else 0.45) and cross is None:
        call = ""
    if fit.broke and cross is not None and count.min() < 3:
        call = ""   # a bounce seen by one camera could be almost anywhere
    if call == "no_cross" and fit.broke:
        call = ""   # it came off something, and it wasn't clearly a post
    frames = np.arange(int(s.frame.min()), int(s.frame.max()) + 1)
    path = {int(i): tuple(float(c) for c in p) for i, p in zip(frames, fit.at(frames / fps))}
    by_cam = [set(s.frame[s.cam == c]) for c in (0, 1)]
    if call == "no_cross" or (call == "post" and cross is None):
        cross = when = None
    return Verdict(call, chance, cross, sigma, when, path, hit, fit.mean_sq, len(by_cam[0] & by_cam[1]), speed)


def one_ball(side: int, dets: list, P, goal: Goal, *, fps: float, wh: tuple[float, float]) -> dict[int, np.ndarray] | None:
    """Where a ball only this camera (0 left, 1 right) saw was in each picture, or None if it isn't one coming in."""
    both = (dets, []) if side == 0 else ([], dets)
    P = np.asarray(P, dtype=float)
    s = _Sights(both, [P, P], [lens_at(P)] * 2, goal, fps, wh, MARK_PX)
    if s.n < MIN_SIGHTS or np.ptp(s.t) < 0.05:
        return None
    fit = _solve(s, float(np.median(s.t)), False)
    if fit is None:
        return None
    if fit.mean_sq > GOOD_FIT:
        # Or one that came in and went back out off a post
        got = _rebound(s, fit, goal, fps) if goal.half > 0 else None
        if got is None or not got[1] or got[0].mean_sq > GOOD_FIT:
            return None
        fit = got[0]
        if fit.sol[5] >= 0 or fit.sol[8] <= 0:
            return None
        return dict(zip(s.frame.tolist(), fit.at(s.t)))
    z = fit.at(np.arange(fit.ends[0] - REACH_S, fit.ends[1] + REACH_S, 1 / 240))[:, 2]
    if not np.any((z[:-1] > 0) & (z[1:] <= 0)):
        return None
    return dict(zip(s.frame.tolist(), fit.at(s.t)))
