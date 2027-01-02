#!/usr/bin/env python3
"""
Render the lens calibration clips: a printed board held up to each goal camera.

Same made pitch as render_pitch_demo.py, but filmed through a lens that bends the
picture and isn't quite centred, like a real one. The true numbers go in
truth.json, so what Scorejury measures can be checked against them.

  python tools/render_calibration.py                    # samples/calibration/
  python tools/render_calibration.py --still 4 --out /tmp/x   # one pose of the board
  python tools/render_calibration.py --shots            # the test shots through the same lenses

Needs the same environment as render_pitch_demo.py.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import cv2
import numpy as np
from mathutils import Matrix, Vector

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import render_pitch_demo as pitch  # noqa: E402
from pitch_shots import LOOKS, TESTS, Shot, clip_times, fly  # noqa: E402
from render_pitch_demo import FX, H, ROOT, W, Nodes, Studio, material, tube  # noqa: E402
from scorejury.charuco_board import BoardConfig, generate_board_image  # noqa: E402

OUT = ROOT / "samples" / "calibration"
BOARD_FPS = 30
HOLD_S, MOVE_S = 0.9, 0.6
WIDE = (1080, 1620)     # rendered wider than the picture, because the lens pulls the edges in
DRAW = (1500, 3600)     # and the board on something bigger still, so it can slide about
SHUTTER = 1 / 120

# What the two lenses are really like: focal lengths and centre in pixels, then k1 k2 p1 p2 k3
LENSES = {
    "left": ((934.0, 932.5, 407.5, 628.0), (-0.178, 0.041, 0.0006, -0.0004, 0.0)),
    "right": ((901.0, 902.0, 393.0, 649.5), (-0.192, 0.047, -0.0005, 0.0007, 0.0)),
}

# Where the board is held: middle of it across and down the picture (0..1), how far
# away in metres, then how it is turned: left-right, up-down, and round, in degrees
POSES = [
    (0.50, 0.50, 0.50, 0, 0, 0),
    (0.32, 0.20, 0.52, 22, -18, 3),
    (0.68, 0.20, 0.52, -24, -16, -4),
    (0.50, 0.32, 0.40, 0, 32, 2),
    (0.24, 0.42, 0.58, 34, 4, -6),
    (0.76, 0.44, 0.58, -34, -4, 5),
    (0.50, 0.58, 0.72, 12, -34, 12),
    (0.30, 0.68, 0.50, 20, 24, 4),
    (0.70, 0.68, 0.50, -20, 26, -5),
    (0.28, 0.86, 0.54, 26, 20, -3),
    (0.72, 0.86, 0.54, -26, 22, 3),
    (0.50, 0.80, 0.44, 4, -28, 0),
    (0.50, 0.14, 0.60, -6, 30, -8),
    (0.44, 0.48, 0.95, 30, -20, 20),
    (0.54, 0.50, 0.42, -28, 12, -14),
    (0.50, 0.40, 0.62, 18, 34, 7),
]


def lens(side: str) -> tuple[np.ndarray, np.ndarray]:
    (fx, fy, cx, cy), dist = LENSES[side]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), np.array(dist)


def through_lens(side: str):
    """Turns a wide, perfect picture into what this lens shows."""
    K, dist = lens(side)
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    # cv2 counts from the middle of the first pixel, Blender from its corner
    rays = cv2.undistortPoints(
        np.stack([u, v], -1).reshape(-1, 1, 2), K, dist,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-10),
    ).reshape(H, W, 2)
    mx = (rays[..., 0] * FX + WIDE[0] / 2 - 0.5).astype(np.float32)
    my = (rays[..., 1] * FX + WIDE[1] / 2 - 0.5).astype(np.float32)
    if min(mx.min(), my.min()) < 0 or mx.max() > WIDE[0] - 1 or my.max() > WIDE[1] - 1:
        raise RuntimeError("WIDE is too small for this lens")
    return lambda img: cv2.remap(img, mx, my, cv2.INTER_CUBIC)


def wide_rig_camera(side: str, size=WIDE):
    """The goal camera, with a margin all round."""
    was = pitch.W, pitch.H
    pitch.W, pitch.H = size
    try:
        return pitch.rig_camera(side)
    finally:
        pitch.W, pitch.H = was


# ── The board ────────────────────────────────────────────────────────────────
def build_board() -> bpy.types.Object:
    """An A4 print on a sheet of plywood, on the end of a pole."""
    art = generate_board_image(BoardConfig())
    h, w = art.shape[:2]
    img = bpy.data.images.new("board", w, h)
    img.pixels.foreach_set(np.dstack([art[::-1, :, ::-1] / 255.0 * 0.86 + 0.025, np.ones((h, w))]).astype(np.float32).ravel())
    img.pack()
    paper = material("paper", (1, 1, 1), 0.75, Specular_IOR_Level=0.25)
    n = Nodes(paper.node_tree)
    tex = n.new("ShaderNodeTexImage", image=img, interpolation="Cubic", extension="EXTEND")
    n.link(n.new("ShaderNodeUVMap").outputs[0], tex.inputs[0])
    n.link(tex.outputs[0], paper.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    ply = material("ply", (0.42, 0.28, 0.15), 0.7)
    pole = material("pole", (0.50, 0.34, 0.17), 0.5)
    px_m = 240 / BoardConfig().square_m
    pw, ph = w / px_m / 2, h / px_m / 2
    parts = [
        pitch.add_mesh("print", [(-pw, -ph, 0.0008), (pw, -ph, 0.0008), (pw, ph, 0.0008), (-pw, ph, 0.0008)],
                       [(0, 1, 2, 3)], paper, uvs=[(0, 0), (1, 0), (1, 1), (0, 1)]),
        pitch.box((-pw - 0.012, -ph - 0.012, -0.012), (pw + 0.012, ph + 0.012, 0), ply),
        tube((0, 0.03, -0.026), (0, -4.0, -0.22), 0.0125, pole),
    ]
    board = bpy.data.objects.new("board", None)
    bpy.context.collection.objects.link(board)
    for p in parts:
        p.parent = board
    board["half"] = (pw + 0.012, ph + 0.012)
    return board


def pose_matrix(side: str, cam_world: Matrix, pose) -> Matrix:
    """Where that pose puts the board. Its face looks back at the camera."""
    x, y, far, turn, nod, roll = pose
    K, _ = lens(side)
    at = Vector(((x * W - K[0, 2]) / K[0, 0] * far, -(y * H - K[1, 2]) / K[1, 1] * far, -far))
    spin = (Matrix.Rotation(math.radians(turn), 4, "Y") @ Matrix.Rotation(math.radians(nod), 4, "X")
            @ Matrix.Rotation(math.radians(roll), 4, "Z"))
    return cam_world @ Matrix.Translation(at) @ spin


def poses_for(side: str) -> list:
    """The right camera gets them mirrored, starting half way round."""
    if side == "left":
        return POSES
    flipped = [(1 - x, y, far, -turn, nod, -roll) for x, y, far, turn, nod, roll in POSES]
    return flipped[8:] + flipped[:8]


def moves(side: str):
    """Hold each pose, then glide to the next, with a slight shake of the hand."""
    poses = [np.array(p, float) for p in poses_for(side)]
    rng = np.random.default_rng(6 + (side == "right"))
    phase = rng.uniform(0, 6.28, (6, 3))
    small = np.array([0.0006, 0.0006, 0.0008, 0.12, 0.12, 0.08])

    def at(second: float):
        """The pose then, which one it is nearest, the next one, and how far along (0..1)."""
        k, into = divmod(second % (len(poses) * (HOLD_S + MOVE_S)), HOLD_S + MOVE_S)
        k, t = int(k), max(0.0, (into - HOLD_S) / MOVE_S)
        t = t * t * (3 - 2 * t)
        nxt = (k + 1) % len(poses)
        shake = np.array([sum(math.sin(f * second * 6.28 + ph) for f, ph in zip((0.7, 1.9, 3.1), row)) / 3 for row in phase])
        return poses[k] * (1 - t) + poses[nxt] * t + shake * small * (1 + 8 * t * (1 - t)), k, nxt, t

    return at


def board_regions(board, st: Studio) -> list[tuple[int, int, int, int]]:
    """Pixels to draw: round the board, and the pole below it."""
    m, (hw, hh) = board.matrix_world, board["half"]

    def cover(pts, top=0):
        uv = [q for p in pts if (q := st.project(m @ Vector(p))) and q[2] > 0.05]
        if not uv:
            return None
        x0, x1 = min(q[0] for q in uv) - 12, max(q[0] for q in uv) + 12
        y0, y1 = max(top, min(q[1] for q in uv) - 12), max(q[1] for q in uv) + 12
        x0, x1 = (int(min(max(v, 0), st.w)) for v in (x0, x1))
        y0, y1 = (int(min(max(v, 0), st.h)) for v in (y0, y1))
        return (x0, y0, x1, y1) if x1 - x0 > 3 and y1 - y0 > 3 else None

    face = cover([(sx * hw, sy * hh, z) for sx in (-1, 1) for sy in (-1, 1) for z in (0, -0.012)])
    along = [(sx * 0.0125, 0.03 - 4.03 * t, -0.026 - 0.194 * t + sx * 0.0125) for t in np.linspace(0, 1, 120) for sx in (-1, 1)]
    edge = face[3] if face else 0
    low = [p for p in along if (q := st.project(m @ Vector(p))) and q[2] > 0.05 and q[1] > edge - 40]
    return [r for r in (face, cover(low, edge)) if r]


def near(ob, cam) -> bool:
    """The upright beside this camera, which can stand in front of the board."""
    xs = [(ob.matrix_world @ v.co) for v in ob.data.vertices[:1]]
    return any(abs(v.x - cam.location.x) < 0.3 and abs(v.y) < 0.3 for v in xs)


def film_board(side: str, board, look, samples: int, only: int | None = None) -> list[np.ndarray]:
    """
    The board is flat, so each pose is drawn once and then slid and tilted into
    every picture, which puts it exactly where the pose says.
    """
    cam, _ = wide_rig_camera(side)
    sc = bpy.context.scene
    sc.render.use_motion_blur = False
    parts = board.children
    for ob in sc.objects:
        ob.hide_render = ob in parts or ob.name.startswith("Sphere")
    st = Studio(cam, None, *WIDE, look.exposure)
    plate = st.shoot(0, samples * 4)

    # The upright beside the camera, which can stand in front of the board
    sc.render.film_transparent = True
    sc.render.image_settings.color_mode = "RGBA"
    for ob in sc.objects:
        ob.hide_render = ob.type == "MESH" and not (ob.name.startswith("tube") and near(ob, cam))
    post = st.shoot(0, samples)[..., 3:].astype(np.float32) / 255

    for ob in sc.objects:
        if ob.type == "MESH":
            ob.hide_render = ob not in parts and not ob.name.startswith("ground")
        if ob.name.startswith("ground"):  # only its green light on the board matters now
            ob.data.materials[0] = material("plain grass", (0.065, 0.145, 0.025), 0.9)
    big, project = wide_rig_camera(side, DRAW)
    st = Studio(big, project, *DRAW, look.exposure)
    world, (hw, hh) = big.matrix_world.copy(), board["half"]
    slide = np.array([(DRAW[k] - WIDE[k]) / 2 for k in (0, 1)])
    square = [Vector((x, y, 0)) for x, y in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))]
    corners = lambda m: np.float32([project(m @ v)[:2] for v in square])
    draw = {}
    for k, pose in enumerate(poses_for(side)):
        if only not in (None, k):
            continue
        board.matrix_world = pose_matrix(side, world, pose)
        bpy.context.view_layer.update()
        layer = np.zeros((DRAW[1], DRAW[0], 4), np.float32)
        for x0, y0, x1, y1 in board_regions(board, st):
            part = st.shoot(0, samples * 2, (x0, y0, x1, y1)).astype(np.float32) / 255
            part[..., :3] *= part[..., 3:]
            layer[y0:y1, x0:x1] = part
        draw[k] = layer, corners(board.matrix_world)
        print(f"{side} pose {k + 1}", flush=True)

    def board_at(second: float) -> np.ndarray:
        pose, k, nxt, t = at(second)
        to, out = corners(pose_matrix(side, world, pose)) - np.float32(slide), 0
        mix = min(max((t - 0.35) / 0.3, 0.0), 1.0)
        for i, share in ((k, 1 - mix), (nxt, mix)):
            if share and i in draw:
                H_ = cv2.getPerspectiveTransform(draw[i][1], to)
                out = out + share * cv2.warpPerspective(draw[i][0], H_, WIDE, flags=cv2.INTER_CUBIC)
        return out

    n = round(len(POSES) * (HOLD_S + MOVE_S) * BOARD_FPS)
    at, bend, rng = moves(side), through_lens(side), np.random.default_rng(3)
    frames = []
    for i in range(n) if only is None else [round((only * (HOLD_S + MOVE_S) + 0.3) * BOARD_FPS)]:
        moving = at(i / BOARD_FPS)[3] > 0
        steps = np.linspace(-0.5, 0.5, 7) * SHUTTER if moving else [0.0]
        layer = sum(board_at(i / BOARD_FPS + d) for d in steps) / len(steps) * (1 - post)
        img = np.clip(layer[..., :3] * 255 + plate * (1 - layer[..., 3:]), 0, 255).astype(np.uint8)
        frames.append(pitch.camera_look(bend(img), rng, look, Shot("", 0, 0, 0, 0, 0), i, False))
    for c in (cam, big):
        bpy.data.objects.remove(c)
    return frames


def write_truth(folder: Path) -> None:
    (folder / "truth.json").write_text(json.dumps({
        "note": "The lenses these clips were made with (tools/render_calibration.py)",
        "image_width": W, "image_height": H,
        **{side: {"camera_matrix": lens(side)[0].tolist(), "dist_coeffs": lens(side)[1].tolist()} for side in LENSES},
    }, indent=2) + "\n")


# ── Shots through the same lenses ────────────────────────────────────────────
LENS_SHOTS = ("in_by_10", "clips_top_in", "out_by_8", "high_14", "fast_close_right", "dead_over_left")


def film_shots(folder: Path, samples: int) -> None:
    for look_id in LOOKS:
        names = [n for n in LENS_SHOTS if TESTS[n].look == look_id]
        if not names:
            continue
        look = LOOKS[look_id]
        ball, to_sun = pitch.build_scene(look)
        for side in LENSES:
            cam, project = wide_rig_camera(side)
            st = Studio(cam, project, *WIDE, look.exposure)
            ball.hide_render = True
            plate, bend = st.shoot(0, samples * 2), through_lens(side)
            ball.hide_render = False
            for name in names:
                shot, flight = TESTS[name], fly(TESTS[name])
                times = clip_times(shot, flight)
                pitch.keyframe_ball(ball, flight, times, look.shutter)
                rng, frames = np.random.default_rng(len(name)), []
                for i, t in enumerate(times):
                    img = plate.copy()
                    ends = [Vector(flight.at(t + d)) for d in (-look.shutter, look.shutter)]
                    r = st.region([(p, pitch.BALL_R) for p in ends], 8)
                    if r:
                        part = st.shoot(i, samples, r)
                        img[r[1]:r[1] + part.shape[0], r[0]:r[0] + part.shape[1]] = part
                    frames.append(pitch.camera_look(bend(img), rng, look, shot, i, False))
                out = folder / name
                out.mkdir(parents=True, exist_ok=True)
                pitch.encode(out / f"{side}.mp4", [cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE) for f in frames], 25)
                print(f"done {name} {side}", flush=True)
            bpy.data.objects.remove(cam)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--look", choices=list(LOOKS), default="day")
    ap.add_argument("--still", type=int, help="render only this pose of the board, for both cameras")
    ap.add_argument("--shots", action="store_true", help="render the shots instead of the board")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    write_truth(args.out)
    if args.shots:
        film_shots(args.out / "shots", args.samples)
        return 0
    look = LOOKS[args.look]
    for side in LENSES:
        ball, _ = pitch.build_scene(look)
        ball.hide_render = True
        board = build_board()
        frames = film_board(side, board, look, args.samples, args.still)
        if args.still is not None:
            cv2.imwrite(str(args.out / f"{side}.png"), frames[0])
            continue
        was, pitch.FPS = pitch.FPS, float(BOARD_FPS)
        pitch.encode(args.out / f"{side}.mp4", [cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE) for f in frames], 23)
        pitch.FPS = was
    if args.still is None:
        (args.out / "meta.json").write_text(json.dumps({
            "schema": 1, "source": "rendered",
            "rotate_deg": 270, "rotate_left_deg": 270, "rotate_right_deg": 270,
            "flip_left": False, "flip_right": False, "fps": BOARD_FPS,
        }, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
