#!/usr/bin/env python3
"""
Render the pictures behind the "how Scorejury works" film: the goal, a
camera up close on its post, then one shot in slow motion with what both goal
cameras saw. tools/film/ draws the goal plane, tracking and words on top.

  python tools/render_explainer.py --out /tmp/film
  python tools/render_explainer.py --out /tmp/film --only camera

Needs the same environment as render_pitch_demo.py.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import cv2
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_pitch_demo as pitch  # noqa: E402
from pitch_shots import BALL_R, BAR_H, HALF, LENS_H, LOOKS, POST_R, POST_TOP, POST_X, Shot, app_xyz, fly  # noqa: E402

FPS = 25
SIZE = (1920, 1080)
SHOT = Shot("Point", 1.15, 4.3, -5.0, 33.0, 18.0, look="day")
SLOW = 0.17             # the shot runs at this speed
BEFORE_S, AFTER_S = 0.92, 0.42

# The film's camera: position, what it looks at, zoom in pixels
VIEWS = {
    "wide": ((-12.0, 27.0, 2.2), (0.0, 0.0, 5.6), 1700),
    "camera": ((2.83, -0.43, 2.93), (3.255, -0.045, 2.625), 1750),
    "shot": ((-8.2, 17.5, 4.3), (1.6, 0.0, 5.4), 1500),
}


def film_camera(view: str):
    at, to, f = VIEWS[view]
    at, fwd = Vector(at), (Vector(to) - Vector(at)).normalized()
    return pitch.add_camera(at, fwd, fwd.cross(Vector((0, 0, 1))).normalized(), f, *SIZE)


def rig_hardware():
    """A camera box clamped to each post, with its cable running down the back."""
    shell = pitch.material("camera shell", (0.035, 0.038, 0.036), 0.42)
    metal = pitch.material("clamp", (0.42, 0.43, 0.44), 0.32, Metallic=1.0)
    glass = pitch.material("lens glass", (0.004, 0.005, 0.012), 0.04, Coat_Weight=1.0)
    led = pitch.material("led", (0.1, 0.8, 0.3), 0.4, Emission_Color=(0.2, 1.0, 0.42, 1), Emission_Strength=9.0)
    cable = pitch.material("cable", (0.012, 0.012, 0.012), 0.55)
    tilt = math.radians(pitch.TILT)
    for s in (-1, 1):
        lens = Vector((s * HALF, -pitch.BEHIND, LENS_H))
        fwd = Vector((-s * math.cos(tilt), 0, math.sin(tilt)))
        side = Vector((0, 1, 0))
        m = Matrix((side.cross(fwd), side, fwd)).transposed().to_4x4()
        m.translation = lens - fwd * 0.012
        parts = [pitch.box((-0.024, -0.031, -0.052), (0.024, 0.031, 0.0), shell),
                 pitch.tube((0, 0, 0), (0, 0, 0.010), 0.0155, shell, n=48),
                 pitch.tube((0, 0, 0.0095), (0, 0, 0.0105), 0.0125, glass, n=48),
                 pitch.box((-0.0245, 0.018, -0.040), (-0.0238, 0.024, -0.034), led)]
        for p in parts:
            p.matrix_world = m
            for mod in [p.modifiers.new("edge", "BEVEL")] if len(p.data.vertices) == 8 else []:
                mod.width, mod.segments = 0.003, 3
        for z in (LENS_H - 0.085, LENS_H - 0.035):
            pitch.tube((s * POST_X, 0, z), (s * POST_X, 0, z + 0.018), POST_R + 0.0035, metal, n=96)
        pts = [lens - fwd * 0.06, lens - fwd * 0.10 + Vector((s * 0.03, -0.04, -0.02)), Vector((s * POST_X, -POST_R - 0.008, LENS_H - 0.22)),
               Vector((s * POST_X, -POST_R - 0.008, 0.05))]
        for a, b in zip(pts, pts[1:]):
            pitch.tube(a, b, 0.0035, cable, n=12)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--only", nargs="+", choices=list(VIEWS), help="only these still pictures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    look = LOOKS[SHOT.look]
    ball, to_sun = pitch.build_scene(look)
    rig_hardware()
    flight = fly(SHOT)
    sc = bpy.context.scene

    ball.hide_render = True
    views = {}
    for name in VIEWS:
        cam, project = film_camera(name)
        views[name] = [[float(f"{v:.6g}") for v in row] for row in project.P]
        if name in (args.only or VIEWS):
            st = pitch.Studio(cam, project, *SIZE, look.exposure)
            sc.render.use_motion_blur = False
            cv2.imwrite(str(args.out / f"{name}.jpg"), st.shoot(0, args.samples * 3), [cv2.IMWRITE_JPEG_QUALITY, 95])
            print(f"done {name}", flush=True)
        bpy.data.objects.remove(cam)
    if args.only:
        return 0
    ball.hide_render = False

    # The shot, from where the film's camera stopped and from the two goal cameras
    n = round((BEFORE_S + AFTER_S) / SLOW * FPS)
    times = flight.cross_t - BEFORE_S + np.arange(n) * SLOW / FPS
    far, plates = pitch.wide_camera, {}
    pitch.wide_camera = lambda high: film_camera("shot")
    slow = pitch.Look(**{**look.__dict__, "shutter": 1 / 1500})
    was, pitch.FPS = pitch.FPS, float(FPS)
    pitch.WIDE_W, pitch.WIDE_H = SIZE
    for view in ("wide", "left", "right"):
        frames, project = pitch.film(ball, to_sun, SHOT, flight, times, slow, view, args.samples, plates)
        for i, f in enumerate(frames):
            if view != "wide":
                f = pitch.camera_look(f, np.random.default_rng(i), look, SHOT, 0, False)
            cv2.imwrite(str(args.out / f"{'shot' if view == 'wide' else view}_{i:04d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"done {view}", flush=True)
    pitch.wide_camera, pitch.FPS = far, was
    rig = {side: [[float(f"{v:.6g}") for v in row] for row in pitch.rig_camera(side)[1].P] for side in ("left", "right")}
    (args.out / "film.json").write_text(json.dumps({
        "fps": FPS, "size": SIZE, "views": views, "shot_frames": n, "slow": SLOW, "rig": rig, "rig_size": [pitch.W, pitch.H],
        "path": [app_xyz(flight.at(t)) for t in times], "cross_frame": BEFORE_S / SLOW * FPS, "cross": app_xyz(flight.cross),
        "half": HALF, "post_top": POST_TOP - LENS_H, "ground": -LENS_H, "bar": BAR_H - LENS_H, "ball": BALL_R, "tilt": pitch.TILT,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
