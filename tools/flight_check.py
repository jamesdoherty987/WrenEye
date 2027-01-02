"""
Thousands of random made flights through the call, in a minute or two.

The Tests page follows a ball in real pictures, a few dozen shots at a time.
This skips the pictures: it works out where each goal camera would see the ball,
adds the wobble and gaps a finder has, and makes the call. The flights have air
drag, spin and bounces off the posts, and are different for every --seed, so it
shows how the call does on shots nobody tuned it for.

    python tools/flight_check.py                    2000 flights at 60 pictures a second
    python tools/flight_check.py --fps 30 --seed 5  other flights, slower cameras
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scorejury.flight_fit import Goal, focal_px, visible

HALF, POST_W, BALL_R, POST_TOP = 3.25, 0.15, 0.11, 8.38   # the goal as the cameras measure it
G = 9.81
WH = (800, 1280)
STEP = 1 / 1000


@dataclass(frozen=True)
class Kick:
    x: float         # where it is aimed on the goal line
    y: float
    v: tuple[float, float, float]   # as it gets there
    drag: float
    curve: float     # steady sideways pull from spin or wind, m/s²
    near: bool       # aimed close to a post


def random_kick(rng: np.random.Generator) -> Kick:
    near = rng.random() < 0.5
    side = rng.choice([-1, 1])
    if near:
        x = side * (HALF + POST_W / 2 + rng.uniform(-0.45, 0.45))
    else:
        x = rng.uniform(-6.0, 6.0)
    pace = rng.uniform(9, 34)
    return Kick(
        float(x), float(rng.uniform(1.8, 16.0)),
        (float(pace * rng.uniform(-0.5, 0.5)), float(rng.uniform(-13, 4)), float(-pace)),
        float(rng.uniform(0.003, 0.017)), float(rng.uniform(-4, 4)), bool(near),
    )


def fly(kick: Kick, before: float = 0.9, after: float = 0.7) -> tuple[np.ndarray, str, np.ndarray | None]:
    """(position every STEP seconds, the true call, where it crossed)."""
    def pull(v):
        return np.array([kick.curve, -G, 0.0]) - kick.drag * np.linalg.norm(v) * v

    # Back from the goal line first, in clear air, then forward from there with the posts in the way
    p, v = np.array([kick.x, kick.y, 0.0]), np.array(kick.v)
    for _ in range(round(before / STEP)):
        mid = v - pull(v) * STEP / 2
        p, v = p - mid * STEP, v - pull(mid) * STEP
    path, cross, hit = [p.copy()], None, False
    for _ in range(round((before + after) / STEP)):
        mid = v + pull(v) * STEP / 2
        q, v = p + mid * STEP, v + pull(mid) * STEP
        for s in (-1, 1):
            d = np.array([q[0] - s * (HALF + POST_W / 2), q[2]])
            gap = float(np.hypot(*d))
            if gap < POST_W / 2 + BALL_R and q[1] < POST_TOP:
                n = d / gap
                q[[0, 2]] = np.array([s * (HALF + POST_W / 2), 0.0]) + n * (POST_W / 2 + BALL_R)
                v[[0, 2]] -= 1.62 * min(float(v[[0, 2]] @ n), 0.0) * n
                hit = True
        if cross is None and p[2] > 0 >= q[2]:
            cross = p + (q - p) * p[2] / (p[2] - q[2])
        p = q
        path.append(p.copy())
    if cross is None:
        call = "post" if hit else "no_cross"
    else:
        x = abs(float(cross[0]))
        call = "goal" if x + BALL_R <= HALF else "wide" if x - BALL_R >= HALF + POST_W else "post"
    return np.array(path), call, cross


def _marked(data: dict, s, off: np.ndarray | None = None, snapped: bool = False):
    """The cameras as the app works them out from marked posts, each mark moved by off (pixels)."""
    from scorejury import stereo_plane_calib as plane
    from scorejury.web_session import rig_cameras

    clicks = plane.ClickState()
    clicks.load_dict(data.get("clicks") or {})
    for i, name in enumerate(("far_l", "far_r", "near_l", "near_r") if off is not None else ()):
        moved = np.array(clicks.exact(name), dtype=float) + off[i]
        if snapped:
            clicks.set_exact(name, moved.tolist())
        else:
            setattr(clicks, name, [(round(x), round(y)) for x, y in moved])
    return (*rig_cameras(data, clicks, s, WH), clicks)


@lru_cache(maxsize=1)
def rig():
    """The Tests page's goal: cameras worked out from its marked posts."""
    from scorejury.settings import AppSettings, apply_settings, resolve_goal_rig

    s = AppSettings()
    baseline, behind, _ = resolve_goal_rig(s, gaa_goal=True)
    s = replace(s, gaa_goal=True, baseline_m=baseline, behind_m=behind)
    apply_settings(s)
    data = json.loads((ROOT / "samples" / "pitch_tests" / "plane.json").read_text(encoding="utf-8"))
    return (*_marked(data, s), baseline, data, s)


def _hide_behind_post(box: list[float], P, pos, at, r: float) -> None:
    """Cut the part of the box that the post beside the camera covers, as it would in a picture."""
    post = np.array([math.copysign(HALF + POST_W / 2, pos[0]) - pos[0], -pos[2]])
    ball = np.array([at[0] - pos[0], at[2] - pos[2]])
    away = float(np.hypot(*ball))
    along = float(post @ ball) / away
    if not 0 < along < away or pos[1] + (at[1] - pos[1]) * along / away > POST_TOP:
        return
    beside = float(post[0] * ball[1] - post[1] * ball[0]) / away
    clear = (abs(beside) - POST_W / 2) * away / along          # from the ball's middle to the post's edge, out there
    if clear >= BALL_R:
        return
    # Which way the post is in the picture
    towards = math.copysign(1.0, beside) * np.array([ball[1], 0.0, -ball[0]]) / away
    spots = [P @ np.append(at + k * towards, 1.0) for k in (0.0, 0.01)]
    way = spots[1][:2] / spots[1][2] - spots[0][:2] / spots[0][2]
    axis = int(abs(way[1]) > abs(way[0]))
    cut = r * (1 - max(0.0, clear) / BALL_R)
    if way[axis] > 0:
        box[axis + 2] -= cut
    else:
        box[axis] += cut


def _sighting(P, pos, at, rng, noise: float, missed: float):
    if not visible(P, pos, at, WH, Goal(HALF, POST_W, BALL_R), POST_TOP):
        return None
    if rng.random() < missed:
        return None
    u, v, w = P @ np.append(at, 1.0)
    r = focal_px(P) * BALL_R / w
    c = np.array([u, v]) / w + rng.normal(0, noise + 0.015 * r, 2)
    r *= math.exp(rng.normal(0, 0.06))
    box = [c[0] - r, c[1] - r, c[0] + r, c[1] + r]
    _hide_behind_post(box, P, pos, at, r)
    if min(box[2] - box[0], box[3] - box[1]) < 5:
        return None
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(WH[0], box[2]), min(WH[1], box[3])
    return ((x0 + x1) / 2, (y0 + y1) / 2, 0.8, np.array([x0, y0, x1, y1]))


def check(job: tuple[int, int, float, float, float, float]) -> dict:
    from scorejury.event_pipeline import FrameDet, decide_from_dets

    seed, i, fps, noise, missed, marks = job
    P1, P2, pos_l, pos_r, clicks, baseline, data, settings = rig()
    rng = np.random.default_rng([seed, i])
    kick = random_kick(rng)
    path, want, cross = fly(kick)
    times = np.arange(rng.uniform(0, 1 / fps), (len(path) - 1) * STEP, 1 / fps)
    truth = [path[round(t / STEP)] for t in times]
    dets = [FrameDet(_sighting(P1, pos_l, at, rng, noise, missed), _sighting(P2, pos_r, at, rng, noise, missed)) for at in truth]
    seen1, seen2 = P1, P2
    if marks:
        # Marks a little off give the app cameras that point a little the wrong way
        seen1, seen2, _, _, clicks = _marked(data, settings, rng.normal(0, marks, (4, 2, 2)), marks < 1)
    got = decide_from_dets(dets, seen1, seen2, pos_l, pos_r, baseline, align_clicks=clicks, fps=fps, wh=WH)
    call = got.call.value if got.call.value in ("goal", "wide", "post") else "no_cross"
    x = None if cross is None else float(cross[0])
    return {
        "i": i, "want": want, "got": call, "x": x, "y": None if cross is None else float(cross[1]),
        "speed": -kick.v[2], "confidence": float(got.confidence),
        "both": sum(d.det_l is not None and d.det_r is not None for d in dets),
        "one": sum((d.det_l is None) != (d.det_r is None) for d in dets),
        "off": None if x is None or got.crossing_xyz is None else 100 * abs(got.crossing_xyz[0] - x),
        "doubt": None if got.cross_doubt_m is None else 200 * got.cross_doubt_m,
        # How far the ball was from the call going the other way
        "gap": None if x is None else 100 * min(abs(abs(x) - HALF + BALL_R), abs(abs(x) - HALF - POST_W - BALL_R)),
        "note": got.message,
    }


def report(rows: list[dict]) -> None:
    n = len(rows)
    right = sum(r["got"] == r["want"] for r in rows)
    none = [r for r in rows if r["got"] == "no_cross" != r["want"]]
    wrong = [r for r in rows if r["got"] not in (r["want"], "no_cross")]
    print(f"{n} flights: {right} right ({right / n:.1%}), {len(none)} left uncalled, {len(wrong)} wrong")
    for title, lo, hi in (("under 2 cm", 0, 2), ("2 to 5 cm", 2, 5), ("5 to 15 cm", 5, 15), ("over 15 cm", 15, 1e9)):
        band = [r for r in rows if r["gap"] is not None and lo <= r["gap"] < hi]
        if band:
            print(f"  {title:<11} from a different call: {len(band):>5} flights, "
                  f"{sum(r['got'] == r['want'] for r in band) / len(band):6.1%} right, "
                  f"{sum(r['got'] == 'no_cross' for r in band) / len(band):6.1%} uncalled, "
                  f"{sum(r['got'] not in (r['want'], 'no_cross') for r in band) / len(band):6.1%} wrong")
    for title, keep in (("both cameras", lambda r: r["both"] >= 4), ("mostly one camera", lambda r: r["both"] < 4)):
        off = [r["off"] for r in rows if r["off"] is not None and keep(r)]
        if off:
            print(f"  crossing off, {title:<18}: middle {np.median(off):.1f} cm, "
                  f"95 in 100 under {np.percentile(off, 95):.1f} cm, worst {max(off):.1f} cm")
    told = [r["off"] <= max(1.0, r["doubt"]) for r in rows if r["off"] is not None and r["doubt"] is not None]
    if told:
        print(f"  crossing within the distance the app promises: {np.mean(told):.0%}")
    print("  wrong:", dict(Counter(f"{r['want']} called {r['got']}" for r in wrong)) or "none")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=2000, help="flights")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--noise", type=float, default=0.8, help="how far off the ball's middle is found, in pixels")
    ap.add_argument("--missed", type=float, default=0.08, help="share of pictures where the ball isn't found")
    ap.add_argument("--marks", type=float, default=0.0, help="how far off each mark on the posts is, in pixels: under 1 counts as moved onto the post, more as a tap")
    ap.add_argument("--save", type=Path, help="write every flight's result here, as JSON")
    args = ap.parse_args()
    jobs = [(args.seed, i, args.fps, args.noise, args.missed, args.marks) for i in range(args.n)]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(check, jobs, chunksize=16))
    report(rows)
    if args.save:
        args.save.write_text(json.dumps(rows), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
