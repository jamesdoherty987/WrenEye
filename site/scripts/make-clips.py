"""Makes the landing page's clips from the rendered pitch shots.

The main four are filmed again at 1080p, the rest use the videos in samples/pitch_tests/.
Scorejury's own tracking, from the saved test run, is drawn on top, and the clip slows
down as the ball reaches the goal line.

    pip install bpy opencv-python-headless
    python site/scripts/make-clips.py --render     # films the main shots, about 10 min each
    python site/scripts/make-clips.py              # draws, encodes, writes src/clips.json
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

SITE = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("only", nargs="*", help="shot ids (default: all)")
ap.add_argument("--repo", type=Path, default=SITE.parent)
ap.add_argument("--work", type=Path, default=Path("/tmp/scorejury-clips"), help="where the 1080p films are kept")
ap.add_argument("--render", action="store_true")
args = ap.parse_args()

SHOTS = args.repo / "samples" / "pitch_tests"
OUT = SITE / "public" / "clips"
MAIN = ["light_sunset_point", "out_by_8", "hits_post_back", "falls_short"]
SMALL = ["fast_night", "light_rain_point", "slow_mist", "fast_close_sunset", "high_23", "wide_drift"]
CAMERAS = "light_sunset_point"
HALF, POST_W, BALL_R = 3.25, 0.15, 0.11
FPS = 30
HOLD = 1.6  # seconds on the last picture

# BGR, the site's colours
AMBER, PAPER, INK = (78, 193, 242), (234, 240, 237), (10, 11, 10)
COLOR = {"goal": (138, 214, 95), "wide": (69, 166, 232), "post": (212, 182, 126), "no_cross": PAPER}


def render(name):
    """The view from the pitch at 1080p, with the repo's own renderer."""
    import bpy  # noqa: F401  (must come before mathutils)
    from mathutils import Vector

    sys.path.insert(0, str(args.repo / "tools"))
    import render_pitch_demo as r

    r.WIDE_W, r.WIDE_H = 1920, 1080

    def camera(high):
        at, to = Vector(r.WIDE_AT), Vector((0.3, 0, 11.0 if high else 5.9))
        fwd = (to - at).normalized()
        return r.add_camera(at, fwd, fwd.cross(Vector((0, 0, 1))).normalized(), 960.0 if high else 1620.0, 1920, 1080)

    r.wide_camera = camera
    shot = r.TESTS[name]
    look = r.LOOKS[shot.look]
    ball, to_sun = r.build_scene(look)
    flight = r.fly(shot)
    view = "wide_high" if shot.height > 9.8 else "wide"
    frames, _ = r.film(ball, to_sun, shot, flight, r.clip_times(shot, flight), look, view, 32, {})
    args.work.mkdir(parents=True, exist_ok=True)
    r.encode(args.work / f"{name}_hd.mp4", frames, 10)


def read(path, turn=None):
    import cv2

    cap, frames = cv2.VideoCapture(str(path)), []
    while (got := cap.read())[0]:
        frames.append(got[1] if turn is None else cv2.rotate(got[1], turn))
    return frames


class Pen:
    """Draws metres on the goal's own axes into a picture, with see-through colours."""

    def __init__(self, img, P):
        self.img, self.P = img, np.array(P)

    def at(self, p):
        u, v, w = self.P @ np.array([*p, 1.0])
        return (u / w, v / w, w) if w > 0.05 else None

    def _blend(self, xy, pad, draw, alpha):
        """`draw` gets a copy of the part round `xy`, and where that part starts."""
        h, w = self.img.shape[:2]
        x0, y0 = (int(max(v / 16 - pad, 0)) for v in xy.min(0))
        x1, y1 = (int(max(v / 16 + pad, 0)) for v in xy.max(0))
        part = self.img[y0 : min(y1, h), x0 : min(x1, w)]
        if alpha <= 0 or not part.size:
            return
        layer = part.copy()
        draw(layer, np.array([x0, y0]) * 16)
        part[:] = np.round(part + (layer.astype(np.float32) - part) * min(alpha, 1)).astype(np.uint8)

    def line(self, pts, color, width, alpha=1.0):
        import cv2

        uv = [q for p in pts if (q := self.at(p))]
        if len(uv) > 1:
            xy = np.array([[round(u * 16), round(v * 16)] for u, v, _ in uv], np.int32)
            self._blend(xy, width + 3, lambda im, o: cv2.polylines(im, [np.int32(xy - o)], False, color, width, cv2.LINE_AA, 4), alpha)

    def fill(self, pts, color, alpha):
        import cv2

        uv = [self.at(p) for p in pts]
        if all(uv):
            xy = np.array([[round(u * 16), round(v * 16)] for u, v, _ in uv], np.int32)
            self._blend(xy, 3, lambda im, o: cv2.fillPoly(im, [np.int32(xy - o)], color, cv2.LINE_AA, 4), alpha)

    def ring(self, p, color, width, radius, alpha=1.0):
        import cv2

        if q := self.at(p):
            xy = np.array([[round(q[0] * 16), round(q[1] * 16)]])
            self._blend(xy, radius + width + 3, lambda im, o: cv2.circle(im, [int(v) for v in (xy - o)[0]], round(radius * 16), color, width, cv2.LINE_AA, 4), alpha)


def timing(cross, last):
    """Which picture shows when: full speed in, half speed over the line, then a hold."""
    start, slow, end = max(0, cross - 58), cross - 16, min(last, cross + 34)
    seq = list(range(start, slow, 2)) + list(range(slow, end + 1))
    return seq + [end] * round(HOLD * FPS), seq.index(cross) / FPS


def runs(path, upto):
    out, last = [], -99
    for i, p in enumerate(path[: upto + 1]):
        if p:
            out.append([p]) if i - last > 8 else out[-1].append(p)
            last = i
    return out


def overlay(img, P, i, since, shot, track, k):
    """`since`: output pictures since the call, below 0 before it."""
    pen = Pen(img, P)
    color = COLOR[track["call"]] if since >= 0 else COLOR["goal"]
    glow = max(0.0, 1 - since / 24) if since >= 0 else 0.0
    cross = track.get("cross")
    top = max(shot["post_top"], cross[1] + 0.8 if cross else 0)

    pen.fill([[-HALF, 0, 0], [HALF, 0, 0], [HALF, top, 0], [-HALF, top, 0]], color, 0.10 + 0.26 * glow)
    for n in range(1, 6):
        x = -HALF + n * 2 * HALF / 6
        pen.line([[x, 0, 0], [x, top, 0]], color, round(k), 0.22)
    for y in range(1, int(np.ceil(top))):
        pen.line([[-HALF, y, 0], [HALF, y, 0]], color, round(k), 0.22)
    pen.line([[-HALF, top, 0], [-HALF, 0, 0], [HALF, 0, 0], [HALF, top, 0]], color, round(2 * k), 0.9)

    tail = shot["path"][max(0, i - 44) : i + 1]
    for n in range(1, len(tail)):
        pen.line(tail[n - 1 : n + 1], PAPER, round(2 * k), 0.75 * n / len(tail))
    for part in runs(track["path"], i):
        pen.line(part, INK, round(6 * k), 0.5)
    for part in runs(track["path"], i):
        pen.line(part, AMBER, round(3.4 * k))
    here = pen.at(shot["path"][i])
    if here and since < 0:
        pen.ring(shot["path"][i], AMBER, round(2 * k), 13 * k)
    if since >= 0 and cross:
        t = min(1, since / 22)
        pen.ring(cross, color, round(3 * k), 13 * k)
        pen.ring(cross, color, round(3 * k), (13 + 46 * (1 - (1 - t) ** 3)) * k, 1 - t)


def encode(name, frames, crf):
    import cv2

    OUT.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    raw = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-"]
    subprocess.run(
        [*raw, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-profile:v", "high", "-preset", "veryslow", "-crf", str(crf),
         "-g", "60", "-movflags", "+faststart", str(OUT / f"{name}.mp4")],
        input=b"".join(f.tobytes() for f in frames), check=True)
    # Shown while the video loads, and in its place when motion is turned off
    cv2.imwrite(str(OUT / f"{name}-start.webp"), frames[0], [cv2.IMWRITE_WEBP_QUALITY, 60])
    cv2.imwrite(str(OUT / f"{name}-end.webp"), frames[-1], [cv2.IMWRITE_WEBP_QUALITY, 68])


def load(name):
    shot = json.loads((SHOTS / name / "shot.json").read_text())
    run = max(p for p in (SHOTS / "results").iterdir() if (p / f"{name}.json").is_file())
    return shot, json.loads((run / f"{name}.json").read_text())


def make(name):
    import cv2

    shot, track = load(name)
    hd = (args.work / f"{name}_hd.mp4").is_file()
    src = read(args.work / f"{name}_hd.mp4") if hd else [f[:720, :1280] for f in read(SHOTS / name / "view.mp4")]
    P = np.array(shot["view"]["P"])
    if hd:
        P[:2] *= 1.5
    # With no crossing, the call comes as the ball lands
    cross = track.get("cross_frame") or min(range(60, shot["frames"]), key=lambda i: shot["path"][i][1])
    seq, call_at = timing(cross, min(len(src), shot["frames"]) - 1)
    out = []
    for n, i in enumerate(seq):
        img = src[i].copy()
        overlay(img, P, i, n - round(call_at * FPS), shot, track, 1.5 if hd else 1.25)
        out.append(img if hd else cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA))
    if name == MAIN[0]:  # an empty goal for the foot of the page
        cv2.imwrite(str(OUT / "ground.webp"), src[0], [cv2.IMWRITE_WEBP_QUALITY, 55])
    encode(name, out, 26 if hd else 25)
    return {"call": track["call"], "callAt": round(call_at, 2)}


def make_cameras():
    """What the two goal cameras see, side by side, with the ball they found."""
    import cv2

    shot, track = load(CAMERAS)
    films = [read(SHOTS / CAMERAS / f"{s}.mp4", cv2.ROTATE_90_COUNTERCLOCKWISE) for s in ("left", "right")]
    seq, call_at = timing(track["cross_frame"], shot["frames"] - 1)
    out = []
    for n, i in enumerate(seq):
        pair = []
        for side, film in enumerate(films):
            img = film[i].copy()
            pen = Pen(img, track["P"][side])
            since = n - round(call_at * FPS)
            far = [HALF if side == 0 else -HALF, 0, 0]
            pen.line([far, [far[0], shot["post_top"], 0]], COLOR["goal"], 3, 0.9)
            for part in runs(track["path"], i):
                pen.line(part, AMBER, 5)
            if box := track["boxes"][i][side]:
                x0, y0, x1, y1 = box
                cv2.rectangle(img, (x0 - 8, y0 - 8), (x1 + 8, y1 + 8), AMBER, 4, cv2.LINE_AA)
            if since >= 0:
                pen.ring(track["cross"], COLOR["goal"], 5, 42)
            pair.append(cv2.resize(img, (540, 864), interpolation=cv2.INTER_AREA))
        out.append(np.hstack([pair[0], np.full((864, 8, 3), INK, np.uint8), pair[1]]))
    encode("cameras", out, 25)


if args.render:
    for name in args.only or MAIN:
        render(name)
else:
    index = SITE / "src" / "clips.json"
    made = json.loads(index.read_text()) if index.is_file() else {}
    for name in args.only or [*MAIN, *SMALL, "cameras"]:
        if name == "cameras":
            make_cameras()
        else:
            made[name] = make(name)
        print("made", name, flush=True)
    index.write_text(json.dumps(made, indent=2) + "\n")
