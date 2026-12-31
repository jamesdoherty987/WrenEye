#!/usr/bin/env python3
"""
Render the outdoor demo clips: a full-size GAA pitch, seen by the goal cameras.

Computer-generated (Blender), so where the ball crosses is known exactly. The two
cameras stand where the app expects them on a 6.5 m goal: clamped to the posts at
the crossbar, 5 cm behind the line, looking up and across at the far post.

  pip install bpy opencv-python-headless      # its own environment, not the app's
  python tools/render_pitch_demo.py --shot point          # samples/demo_pitch_point
  python tools/render_pitch_demo.py --shot all --view wide --out /tmp/wide
  python tools/render_pitch_demo.py --shot wide --still /tmp/look.png --view wide

The posts in each folder's plane.json are worked out from the camera positions.
Coordinates below are Blender's: x right, y up the field, z height. The app's
X, Y, Z are x, z − LENS_H, y.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import bpy
import cv2
import numpy as np
from mathutils import Euler, Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]

# ── The goal and the cameras (must match the app's GAA settings) ─────────────
HALF = 3.25             # inner face of each post from the middle
POST_R = 0.075
POST_X = HALF + POST_R
POST_TOP = 11.0         # club posts are usually taller than the 7 m minimum
BAR_H = 2.5
LENS_H = 2.62           # just above the bar; the app's Y = 0
BEHIND = 0.05
TILT = 62.0
W, H = 800, 1280        # as the app shows it; stored sideways like the camera sends it
FX = (W / 2) / math.tan(math.radians(47.3 / 2))
FPS = 60.0
CLIP_S = 3.4
CROSS_S = 1.9           # when the ball reaches the line in the rig clips
EXPOSURE_S = 1 / 500

BALL_R = 0.11
G = 9.81
SUN_EL, SUN_AZ = 40.0, 38.0   # azimuth from up-the-field towards the right post
STOP_NET_Y = -9.0

WIDE_W, WIDE_H, WIDE_FPS = 1280, 720, 30.0
EXPOSURE_EV = 0.4


@dataclass(frozen=True)
class Shot:
    call: str
    x: float            # where the centre of the ball crosses, metres from the middle
    height: float       # and how far above the crossbar cameras
    from_x: float       # where it was kicked
    from_y: float
    speed: float        # towards the goal, m/s
    about: str


SHOTS = {
    "point": Shot("goal", -0.90, 4.6, 7.0, 33.0, 17.0, "between the posts"),
    "point_2": Shot("goal", 2.95, 4.0, -9.0, 30.0, 18.0, "just inside the right post"),
    "wide": Shot("wide", -3.85, 9.3, 7.8, 33.0, 17.0, "outside the left post, above its top"),
    "post": Shot("post", 3.325, 8.95, -6.0, 31.0, 16.0, "straight over the top of the right post"),
}


# ── Ball flight ──────────────────────────────────────────────────────────────
def flight(shot: Shot, t: float) -> tuple[Vector, float]:
    """Centre of the ball `t` seconds from crossing the line, and seconds since the kick."""
    t_cross = shot.from_y / shot.speed
    z_cross = shot.height + LENS_H
    vx = (shot.x - shot.from_x) / t_cross
    vz = (z_cross - BALL_R + 0.5 * G * t_cross**2) / t_cross
    s = max(t + t_cross, 0.0)
    y = shot.from_y - shot.speed * s
    if y > STOP_NET_Y + BALL_R:
        z = BALL_R + vz * s - 0.5 * G * s * s
        return Vector((shot.from_x + vx * s, y, z)), s
    # Into the ball-stop net: it kills the shot, and the ball drops down it
    s_net = (shot.from_y - STOP_NET_Y - BALL_R) / shot.speed
    p = np.array([shot.from_x + vx * s_net, STOP_NET_Y + BALL_R, BALL_R + vz * s_net - 0.5 * G * s_net**2])
    v = np.array([vx * 0.15, 0.9, (vz - G * s_net) * 0.25])
    dt = 1 / 480
    for _ in range(int((s - s_net) / dt)):
        v[2] -= G * dt
        p += v * dt
        if p[2] < BALL_R and v[2] < 0:
            p[2] = BALL_R
            v *= (0.7, 0.7, -0.5)
    return Vector(p), s


# ── Materials ────────────────────────────────────────────────────────────────
def material(name, color, rough=0.6, **inputs):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    for k, v in inputs.items():
        b.inputs[k.replace("_", " ")].default_value = v
    return m


class Nodes:
    """Small helper for writing shader maths as code."""

    def __init__(self, tree):
        self.t = tree

    def new(self, kind, **props):
        n = self.t.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def link(self, a, b):
        self.t.links.new(a, b)

    def math(self, op, *args):
        n = self.new("ShaderNodeMath", operation=op)
        for i, a in enumerate(args):
            if isinstance(a, (int, float)):
                n.inputs[i].default_value = a
            else:
                self.link(a, n.inputs[i])
        return n.outputs[0]

    def noise(self, vec, scale, detail=4.0, rough=0.5):
        n = self.new("ShaderNodeTexNoise")
        self.link(vec, n.inputs["Vector"])
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = rough
        return n.outputs[0]

    def ramp(self, fac, *stops):
        n = self.new("ShaderNodeValToRGB")
        els = n.color_ramp.elements
        while len(els) < len(stops):
            els.new(0.5)
        for e, (pos, col) in zip(els, stops):
            e.position = pos
            e.color = (*col, 1)
        self.link(fac, n.inputs[0])
        return n.outputs[0]

    def mix(self, fac, a, b, blend="MIX"):
        n = self.new("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        for sock, v in ((n.inputs[0], fac), (n.inputs[6], a), (n.inputs[7], b)):
            if isinstance(v, (int, float)):
                sock.default_value = v
            elif isinstance(v, tuple):
                sock.default_value = (*v, 1)
            else:
                self.link(v, sock)
        return n.outputs[2]


def net_material(name, cell, thread, color):
    m = material(name, color, 0.8)
    n = Nodes(m.node_tree)
    b = m.node_tree.nodes["Principled BSDF"]
    sep = n.new("ShaderNodeSeparateXYZ")
    n.link(n.new("ShaderNodeUVMap").outputs[0], sep.inputs[0])
    lines = [
        n.math("LESS_THAN", n.math("FRACT", n.math("DIVIDE", sep.outputs[i], cell)), thread / cell)
        for i in (0, 1)
    ]
    n.link(n.math("MAXIMUM", *lines), b.inputs["Alpha"])
    return m


def ball_image():
    """18 white leather panels with dark seams, three to each side of a cube."""
    h, w = 1024, 2048
    lon = (np.arange(w) + 0.5) / w * 2 * np.pi - np.pi
    lat = (np.arange(h) + 0.5) / h * np.pi - np.pi / 2
    lon, lat = np.meshgrid(lon, lat)
    d = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    face = np.abs(d).argmax(-1)
    gap = np.full((h, w), 9.0)
    tone = np.ones((h, w))
    rng = np.random.default_rng(4)
    for ax in range(3):
        m = face == ax
        a = np.abs(d[..., ax][m])
        u = np.arctan(d[..., (ax + 1) % 3][m] / a) / (np.pi / 4)
        v = np.arctan(d[..., (ax + 2) % 3][m] / a) / (np.pi / 4)
        gap[m] = np.minimum.reduce([1 - np.abs(u), 1 - np.abs(v), np.abs(np.abs(u) - 1 / 3)])
        strip = np.clip(((u + 1) * 1.5).astype(int), 0, 2) + 3 * (d[..., ax][m] > 0)
        tone[m] = (0.93 + 0.07 * rng.random(6))[strip]
    seam = np.clip((gap - 0.012) / 0.03, 0, 1)
    scuff = cv2.GaussianBlur(rng.random((h, w)), (0, 0), 14)
    scuff = 1 - 0.18 * np.clip((scuff - scuff.mean()) / scuff.std(), 0, 2) / 2
    rgb = np.array([0.80, 0.79, 0.75]) * (tone * scuff)[..., None]
    rgb = rgb * seam[..., None] + np.array([0.03, 0.03, 0.035]) * (1 - seam[..., None])
    img = bpy.data.images.new("ball", w, h, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(np.dstack([rgb, np.ones((h, w))]).astype(np.float32).ravel())
    img.pack()
    return img


# ── Geometry ─────────────────────────────────────────────────────────────────
def add_mesh(name, verts, faces, mat, uvs=None, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(int(i) for i in f) for f in faces])
    if uvs is not None:
        layer = me.uv_layers.new()
        layer.data.foreach_set("uv", np.asarray(uvs, dtype=np.float32)[[i for f in faces for i in f]].ravel())
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    for m in mat if isinstance(mat, (list, tuple)) else [mat]:
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob


def tube(a, b, r, mat, r2=None, n=32):
    a, b = Vector(a), Vector(b)
    q = (b - a).to_track_quat("Z", "Y")
    verts, faces = [], []
    for p, rad in ((a, r), (b, r if r2 is None else r2)):
        verts += [p + q @ Vector((rad * math.cos(2 * math.pi * i / n), rad * math.sin(2 * math.pi * i / n), 0)) for i in range(n)]
    faces = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    ob = add_mesh("tube", verts, [*faces, tuple(range(n, 2 * n))], mat, smooth=True)
    ob.data.polygons[-1].use_smooth = False
    return ob


def box(lo, hi, mat):
    (a, b, c), (d, e, f) = lo, hi
    v = [(a, b, c), (d, b, c), (d, e, c), (a, e, c), (a, b, f), (d, b, f), (d, e, f), (a, e, f)]
    return add_mesh("box", v, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mat)


def sheet(corners, mat):
    """A flat panel whose UVs are in metres."""
    c = [Vector(p) for p in corners]
    u, v = (c[1] - c[0]).length, (c[3] - c[0]).length
    return add_mesh("sheet", c, [(0, 1, 2, 3)], mat, uvs=[(0, 0), (u, 0), (u, v), (0, v)])


def pitch_image():
    """Line markings for the scoring end, 5 cm to a pixel: x −50…50, y −20…80."""
    s, n = 20, 2000
    img = np.zeros((n, n), np.uint8)
    px = lambda x, y: (round((x + 50) * s), round((y + 20) * s))
    ln = lambda *p: cv2.polylines(img, [np.array([px(*q) for q in p])], False, 255, 2, cv2.LINE_AA)
    ln((-43, 80), (-43, 0), (43, 0), (43, 80))
    for y in (13, 20, 45, 65):
        ln((-43, y), (43, y))
    ln((-7, 0), (-7, 4.5), (7, 4.5), (7, 0))
    ln((-9.5, 0), (-9.5, 13), (9.5, 13), (9.5, 0))
    arc = [(13 * math.cos(a), 20 + 13 * math.sin(a)) for a in np.linspace(0, math.pi, 60)]
    ln(*arc)
    out = bpy.data.images.new("lines", n, n)
    out.colorspace_settings.name = "Non-Color"
    f = cv2.GaussianBlur(img, (0, 0), 0.7).astype(np.float32) / 255
    out.pixels.foreach_set(np.dstack([f, f, f, np.ones_like(f)]).ravel())
    out.pack()
    return out


def grass_material():
    m = material("grass", (0.05, 0.12, 0.02), 0.75, Specular_IOR_Level=0.2)
    n = Nodes(m.node_tree)
    b = m.node_tree.nodes["Principled BSDF"]
    pos = n.new("ShaderNodeNewGeometry").outputs["Position"]
    sep = n.new("ShaderNodeSeparateXYZ")
    n.link(pos, sep.inputs[0])
    stripe = n.math("GREATER_THAN", n.math("SINE", n.math("MULTIPLY", sep.outputs[1], math.pi / 6.5)), 0.0)
    base = n.mix(stripe, (0.050, 0.125, 0.018), (0.080, 0.175, 0.030))
    big = n.ramp(n.noise(pos, 0.35, 6), (0.35, (0.65, 0.68, 0.55)), (0.7, (1.25, 1.15, 1.1)))
    fine = n.ramp(n.noise(pos, 28, 6, 0.75), (0.3, (0.45, 0.5, 0.4)), (0.72, (1.5, 1.45, 1.3)))
    col = n.mix(1.0, n.mix(1.0, base, big, "MULTIPLY"), fine, "MULTIPLY")
    # Worn ground in the goal mouth
    r2 = n.math("ADD", n.math("POWER", n.math("DIVIDE", sep.outputs[0], 3.6), 2), n.math("POWER", n.math("DIVIDE", n.math("SUBTRACT", sep.outputs[1], 1.2), 2.2), 2))
    worn = n.math("MULTIPLY", n.math("MAXIMUM", n.math("SUBTRACT", 1.0, r2), 0.0), n.noise(pos, 2.2, 6))
    col = n.mix(worn, col, (0.17, 0.12, 0.06))
    uv = n.new("ShaderNodeCombineXYZ")
    n.link(n.math("DIVIDE", n.math("ADD", sep.outputs[0], 50), 100), uv.inputs[0])
    n.link(n.math("DIVIDE", n.math("ADD", sep.outputs[1], 20), 100), uv.inputs[1])
    tex = n.new("ShaderNodeTexImage", image=pitch_image(), extension="CLIP")
    n.link(uv.outputs[0], tex.inputs[0])
    paint = n.math("MULTIPLY", tex.outputs[0], n.ramp(n.noise(pos, 14, 4), (0.3, (0.55,) * 3), (0.55, (0.95,) * 3)))
    n.link(n.mix(paint, col, (0.78, 0.8, 0.76)), b.inputs["Base Color"])
    bump = n.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.6
    bump.inputs["Distance"].default_value = 0.03
    n.link(n.noise(pos, 40, 5, 0.7), bump.inputs["Height"])
    n.link(bump.outputs[0], b.inputs["Normal"])
    return m


def leaf_material(name, a, b_):
    m = material(name, a, 0.55, Transmission_Weight=0.0)
    n = Nodes(m.node_tree)
    b = m.node_tree.nodes["Principled BSDF"]
    pos = n.new("ShaderNodeNewGeometry").outputs["Position"]
    col = n.ramp(n.noise(pos, 1.3, 5, 0.7), (0.3, a), (0.7, b_))
    n.link(col, b.inputs["Base Color"])
    trans = n.new("ShaderNodeBsdfTranslucent")
    n.link(n.mix(1.0, col, (1.5, 1.7, 0.6), "MULTIPLY"), trans.inputs[0])
    mix = n.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = 0.35
    n.link(b.outputs[0], mix.inputs[1])
    n.link(trans.outputs[0], mix.inputs[2])
    n.link(mix.outputs[0], m.node_tree.nodes["Material Output"].inputs[0])
    return m


def tree_mesh(seed, leaf_mat, bark_mat, height=14.0, leaves=85000):
    """Trunk and branches with leaves scattered round the branch ends."""
    rng = np.random.default_rng(seed)
    verts, faces, tips = [], [], []

    def limb(p, d, length, r, depth):
        q = p + d * length
        side = np.cross(d, [0.3, 0.5, 0.8])
        side /= np.linalg.norm(side)
        up = np.cross(d, side)
        k = len(verts)
        for c, rad in ((p, r), (q, r * 0.65)):
            verts.extend(c + rad * (math.cos(a) * side + math.sin(a) * up) for a in np.arange(6) * math.pi / 3)
        faces.extend((k + i, k + (i + 1) % 6, k + 6 + (i + 1) % 6, k + 6 + i) for i in range(6))
        if depth >= 2:
            tips.append((q, length))
        if depth == 5:
            return
        for _ in range(3 if depth else 6):
            nd = d + rng.normal(0, 0.55 if depth else 0.75, 3)
            nd[2] = nd[2] * 0.8 + 0.12
            nd /= np.linalg.norm(nd)
            limb(p + d * length * rng.uniform(0.55, 1.0), nd, length * rng.uniform(0.6, 0.82), r * 0.55, depth + 1)

    limb(np.zeros(3), np.array([0.0, 0.0, 1.0]), height * 0.32, height * 0.022, 0)
    n_bark = len(faces)
    pts = np.array([t[0] for t in tips])
    keep = pts[rng.integers(0, len(pts), leaves)] + rng.normal(0, 0.34, (leaves, 3)).clip(-0.7, 0.7)
    a = rng.normal(size=(leaves, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(a, rng.normal(size=(leaves, 3)))
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    size = rng.uniform(0.035, 0.075, (leaves, 1))
    k = len(verts)
    quads = np.stack([keep - a * size, keep + b * size * 0.6, keep + a * size, keep - b * size * 0.6], 1).reshape(-1, 3)
    v = np.vstack([np.array(verts), quads])
    v *= height / v[:, 2].max()
    f = faces + [(k + 4 * i, k + 4 * i + 1, k + 4 * i + 2, k + 4 * i + 3) for i in range(leaves)]
    ob = add_mesh(f"tree{seed}", v, f, [bark_mat, leaf_mat])
    ob.data.polygons.foreach_set("material_index", [0] * n_bark + [1] * leaves)
    bpy.context.collection.objects.unlink(ob)
    return ob.data


def hedge_mesh(leaf_mat, leaves=45000):
    """An 8.6 m length of clipped hedge."""
    rng = np.random.default_rng(3)
    at = rng.uniform((-4.3, -0.7, 0), (4.3, 0.7, 2.3), (leaves, 3)) + rng.normal(0, 0.07, (leaves, 3))
    a, b = (v / np.linalg.norm(v, axis=1, keepdims=True) * rng.uniform(0.03, 0.06, (leaves, 1))
            for v in rng.normal(size=(2, leaves, 3)))
    v = np.stack([at - a, at + b, at + a, at - b], 1).reshape(-1, 3)
    ob = add_mesh("hedge", v, np.arange(4 * leaves).reshape(-1, 4), leaf_mat)
    bpy.context.collection.objects.unlink(ob)
    return ob.data


def grass_blades(cx, cy, mat):
    rng = np.random.default_rng(1)
    n = 260000
    r = 1.2 + 13 * rng.random(n) ** 1.3
    a = rng.uniform(0, 2 * math.pi, n)
    root = np.stack([cx + r * np.cos(a), cy + r * np.sin(a), np.zeros(n)], 1)
    az = rng.uniform(0, 2 * math.pi, n)
    side = np.stack([np.cos(az), np.sin(az), np.zeros(n)], 1) * rng.uniform(0.002, 0.004, (n, 1))
    tip = root + np.concatenate([rng.normal(0, 0.012, (n, 2)), rng.uniform(0.02, 0.045, (n, 1))], 1)
    v = np.stack([root - side, root + side, tip], 1).reshape(-1, 3)
    add_mesh("blades", v, np.arange(3 * n).reshape(-1, 3), mat)


def sky(world):
    world.use_nodes = True
    n = Nodes(world.node_tree)
    bg = world.node_tree.nodes["Background"]
    tex = n.new("ShaderNodeTexSky", sky_type="MULTIPLE_SCATTERING", sun_disc=False)
    tex.sun_elevation = math.radians(SUN_EL)
    tex.sun_rotation = math.radians(SUN_AZ)
    direction = n.new("ShaderNodeTexCoord").outputs["Generated"]
    sep = n.new("ShaderNodeSeparateXYZ")
    n.link(direction, sep.inputs[0])
    # Flat cloud layer: look-direction carried out to a plane overhead
    z = n.math("MAXIMUM", n.math("ADD", sep.outputs[2], 0.10), 0.03)
    uv = n.new("ShaderNodeCombineXYZ")
    n.link(n.math("DIVIDE", sep.outputs[0], z), uv.inputs[0])
    n.link(n.math("DIVIDE", sep.outputs[1], z), uv.inputs[1])
    uv.inputs[2].default_value = 3.7
    warp = n.new("ShaderNodeVectorMath", operation="ADD")
    w = n.new("ShaderNodeTexNoise")
    n.link(uv.outputs[0], w.inputs["Vector"])
    w.inputs["Scale"].default_value = 1.6
    scaled = n.new("ShaderNodeVectorMath", operation="SCALE")
    n.link(w.outputs[1], scaled.inputs[0])
    scaled.inputs["Scale"].default_value = 0.45
    n.link(uv.outputs[0], warp.inputs[0])
    n.link(scaled.outputs[0], warp.inputs[1])
    shape = n.noise(warp.outputs[0], 1.35, 12, 0.56)
    cover = n.ramp(shape, (0.47, (0,) * 3), (0.66, (1,) * 3))
    # Thick parts are greyer underneath
    shade = n.ramp(shape, (0.52, (1.0, 1.0, 1.0)), (0.78, (0.52, 0.55, 0.60)))
    cloud = n.mix(1.0, shade, (7.6, 7.6, 7.7), "MULTIPLY")
    n.link(n.mix(cover, tex.outputs[0], cloud), bg.inputs[0])
    bg.inputs[1].default_value = 0.16


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.world = bpy.data.worlds.new("sky")
    sky(sc.world)
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.6
    sun.data.angle = math.radians(0.6)
    sun.data.color = (1.0, 0.95, 0.87)
    el, az = math.radians(SUN_EL), math.radians(SUN_AZ)
    to_sun = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
    sun.rotation_euler = to_sun.to_track_quat("Z", "Y").to_euler()
    bpy.context.collection.objects.link(sun)

    white = material("post paint", (0.80, 0.80, 0.78), 0.38)
    n = Nodes(white.node_tree)
    pos = n.new("ShaderNodeNewGeometry").outputs["Position"]
    n.link(n.ramp(n.noise(pos, 3.0, 8, 0.7), (0.32, (0.62, 0.62, 0.57)), (0.6, (0.82, 0.82, 0.80))),
           white.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    steel = material("steel", (0.32, 0.34, 0.35), 0.45, Metallic=0.7)
    dark = material("dark", (0.03, 0.035, 0.03), 0.6)
    concrete = material("concrete", (0.42, 0.41, 0.38), 0.9)
    green = material("green steel", (0.02, 0.11, 0.05), 0.5)
    grass = grass_material()

    size = 400
    add_mesh("ground", [(-size, -size, 0), (size, -size, 0), (size, size, 0), (-size, size, 0)], [(0, 1, 2, 3)], grass)

    # Goal: two uprights, crossbar, net on stanchions
    for s in (-1, 1):
        tube((s * POST_X, 0, 0), (s * POST_X, 0, POST_TOP), POST_R, white, n=96)
        tube((s * POST_X, -1.6, 0), (s * POST_X, -1.6, 2.1), 0.03, steel)
        tube((s * POST_X, -1.6, 2.1), (s * POST_X, -0.05, BAR_H - 0.1), 0.02, steel)
    tube((-POST_X, 0, BAR_H), (POST_X, 0, BAR_H), 0.055, white)
    net = net_material("goal net", 0.10, 0.006, (0.85, 0.85, 0.85))
    x = POST_X
    sheet([(-x, -1.6, 0), (x, -1.6, 0), (x, -1.6, 2.1), (-x, -1.6, 2.1)], net)
    sheet([(-x, -1.6, 2.1), (x, -1.6, 2.1), (x, -0.05, 2.45), (-x, -0.05, 2.45)], net)
    for s in (-1, 1):
        sheet([(s * x, -1.6, 0), (s * x, -0.05, 0), (s * x, -0.05, 2.45), (s * x, -1.6, 2.1)], net)

    # Ball-stop net behind the goal
    stop = net_material("stop net", 0.12, 0.004, (0.04, 0.06, 0.045))
    y = STOP_NET_Y
    for px in np.linspace(-20, 20, 6):
        tube((px, y, 0), (px, y, 13), 0.09, green, r2=0.06)
        tube((px, y, 12.6), (px, y - 4.5, 0), 0.012, steel, n=8)
    tube((-20, y, 12.9), (20, y, 12.9), 0.010, dark, n=8)
    tube((-20, y, 6.5), (20, y, 6.5), 0.006, dark, n=8)
    sheet([(-20, y, 0.1), (20, y, 0.1), (20, y, 12.9), (-20, y, 12.9)], stop)

    # Rail round the pitch
    for y0, x0, x1 in ((-11, -50, 50),):
        for px in np.arange(x0, x1 + 1, 2.5):
            tube((px, y0, 0), (px, y0, 1.05), 0.03, white, n=12)
        for z in (0.55, 1.05):
            tube((x0, y0, z), (x1, y0, z), 0.025, white, n=12)
    for s in (-1, 1):
        for py in np.arange(-11, 90, 2.5):
            tube((s * 50, py, 0), (s * 50, py, 1.05), 0.03, white, n=12)
        tube((s * 50, -11, 1.05), (s * 50, 90, 1.05), 0.025, white, n=12)

    # Floodlights at both ends of the goal line
    lamp = material("lamp", (0.75, 0.78, 0.8), 0.15, Metallic=0.6)
    for s in (-1, 1):
        px, py = s * 37, 3.0
        tube((px, py, 0), (px, py, 24), 0.24, steel, r2=0.13)
        for row in range(3):
            z = 22.6 + row * 0.75
            tube((px, py - 1.7, z), (px, py + 1.7, z), 0.05, steel, n=8)
            for k in (-1.35, -0.45, 0.45, 1.35):
                ob = box((-0.13, -0.32, -0.25), (0.13, 0.32, 0.25), [dark])
                ob.location = (px - s * 0.2, py + k, z)
                ob.rotation_euler = Euler((0, s * 0.55, 0))
                face = box((-0.02, -0.28, -0.21), (0.0, 0.28, 0.21), lamp)
                face.location = ob.location - Vector((s * 0.13, 0, 0.07))
                face.rotation_euler = ob.rotation_euler

    # Little stand on the left
    for i in range(7):
        box((-58 - i * 0.8, 18, 0), (-57.2 - i * 0.8, 62, 0.45 * (i + 1)), concrete)
    for py in np.linspace(18, 62, 9):
        tube((-62.5, py, 0), (-62.5, py, 7.2), 0.10, green)
    roof = sheet([(-55.5, 17, 7.6), (-55.5, 63, 7.6), (-64, 63, 6.6), (-64, 17, 6.6)], green)
    roof.name = "roof"

    # Trees
    bark = material("bark", (0.10, 0.075, 0.05), 0.95)
    leaves = [
        leaf_material("ash", (0.035, 0.085, 0.015), (0.085, 0.165, 0.030)),
        leaf_material("sycamore", (0.022, 0.060, 0.012), (0.060, 0.120, 0.022)),
    ]
    kinds = [tree_mesh(i, leaves[i % 2], bark) for i in range(5)]
    rng = np.random.default_rng(7)
    spots = [(px + rng.uniform(-2, 2), rng.uniform(-30, -23), rng.uniform(0.75, 1.2)) for px in np.arange(-85, 86, 6.0)]
    spots += [(px + rng.uniform(-3, 3), rng.uniform(-46, -36), rng.uniform(1.0, 1.45)) for px in np.arange(-100, 101, 8.0)]
    for s in (-1, 1):
        spots += [(s * rng.uniform(68, 78), py + rng.uniform(-2, 2), rng.uniform(0.8, 1.3)) for py in np.arange(-22, 110, 7.0)]
    # Big ones by the end line: these are what the goal cameras see low in the frame
    spots += [(27, -13, 1.45), (35, -16, 1.5), (-27, -13, 1.45), (-54, 13, 1.7), (54, 14, 1.7)]
    # Hedge, and hills far off
    hedge = hedge_mesh(leaves[1])
    for px in np.arange(-96, 97, 8.0):
        ob = bpy.data.objects.new("hedge", hedge)
        ob.location = (px, -20 + rng.uniform(-0.3, 0.3), 0)
        ob.scale = (rng.choice([-1, 1]), 1, rng.uniform(0.9, 1.15))
        bpy.context.collection.objects.link(ob)
    hill = material("hills", (0.020, 0.040, 0.018), 1.0)
    a = np.linspace(0, 2 * np.pi, 181)
    crest = 17 + 6 * np.sin(3 * a + 1) + 3 * np.sin(11 * a) + 1.2 * np.sin(29 * a)
    ring = [(300 * math.cos(t), 300 * math.sin(t), z) for t, h in zip(a, crest) for z in (-1, h)]
    add_mesh("hills", ring, [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(180)], hill)
    for px, py, k in spots:
        ob = bpy.data.objects.new("tree", kinds[int(rng.integers(len(kinds)))])
        ob.location = (px, py, -0.1)
        ob.rotation_euler = (0, 0, rng.uniform(0, 6.28))
        ob.scale = (k * rng.uniform(0.9, 1.15), k * rng.uniform(0.9, 1.15), k)
        bpy.context.collection.objects.link(ob)

    # Ball
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=BALL_R)
    ball = bpy.context.object
    bpy.ops.object.shade_smooth()
    leather = material("leather", (0.8, 0.8, 0.8), 0.42)
    n = Nodes(leather.node_tree)
    tex = n.new("ShaderNodeTexImage", image=ball_image())
    b = leather.node_tree.nodes["Principled BSDF"]
    n.link(tex.outputs[0], b.inputs["Base Color"])
    bump = n.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.002
    n.link(tex.outputs[0], bump.inputs["Height"])
    n.link(bump.outputs[0], b.inputs["Normal"])
    ball.data.materials.append(leather)
    return ball, to_sun, leaves[0]


# ── Cameras ──────────────────────────────────────────────────────────────────
def rig_camera(side: str):
    s = -1 if side == "left" else 1
    t = math.radians(TILT)
    fwd = Vector((-s * math.cos(t), 0, math.sin(t)))
    right = fwd.cross(Vector((0, 0, 1))).normalized()
    return add_camera(Vector((s * HALF, -BEHIND, LENS_H)), fwd, right, FX, W, H)


def wide_camera():
    at, to = Vector((-7.5, 25.0, 1.75)), Vector((0.3, 0, 5.9))
    fwd = (to - at).normalized()
    return add_camera(at, fwd, fwd.cross(Vector((0, 0, 1))).normalized(), 1080.0, WIDE_W, WIDE_H)


def add_camera(at, fwd, right, f, w, h):
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    bpy.context.collection.objects.link(cam)
    up = right.cross(fwd)
    m = Matrix((right, up, -fwd)).transposed().to_4x4()
    m.translation = at
    cam.matrix_world = m
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36.0
    cam.data.lens = 36.0 * f / w
    cam.data.clip_start = 0.004
    cam.data.clip_end = 2000

    def project(p):
        q = Vector(p) - at
        z = q.dot(fwd)
        return (w / 2 + f * q.dot(right) / z, h / 2 - f * q.dot(up) / z, z) if z > 0.02 else None

    return cam, project


# ── Rendering ────────────────────────────────────────────────────────────────
class Studio:
    def __init__(self, cam, project, w, h, exposure):
        self.project, self.w, self.h = project, w, h
        sc = self.sc = bpy.context.scene
        sc.camera = cam
        sc.render.engine = "CYCLES"
        sc.cycles.device = "CPU"
        sc.cycles.use_denoising = True
        sc.cycles.use_adaptive_sampling = True
        sc.cycles.max_bounces = 6
        sc.cycles.transparent_max_bounces = 24
        sc.render.resolution_x, sc.render.resolution_y = w, h
        sc.render.resolution_percentage = 100
        sc.render.use_persistent_data = True
        sc.view_settings.view_transform = "AgX"
        sc.view_settings.look = "AgX - Medium High Contrast"
        sc.view_settings.exposure = exposure
        sc.render.image_settings.file_format = "PNG"
        self.tmp = Path(tempfile.mkdtemp())

    def shoot(self, frame, samples, region=None):
        """Render the frame, or only `region` (x0, y0, x1, y1 in pixels)."""
        r = self.sc.render
        self.sc.cycles.samples = samples
        r.use_border = r.use_crop_to_border = region is not None
        if region is not None:
            x0, y0, x1, y1 = region
            r.border_min_x, r.border_max_x = x0 / self.w, x1 / self.w
            r.border_min_y, r.border_max_y = 1 - y1 / self.h, 1 - y0 / self.h
        self.sc.frame_set(frame)
        r.filepath = str(self.tmp / "out.png")
        bpy.ops.render.render(write_still=True)
        return cv2.imread(r.filepath)

    def region(self, at_points, pad):
        """Pixels covering these spheres (centre, radius), or None when out of shot."""
        uv = [(self.project(p), r) for p, r in at_points]
        if any(q is None for q, _ in uv):
            return None
        f = self.sc.camera.data.lens * self.w / 36.0
        x0 = min(q[0] - f * r / q[2] for q, r in uv) - pad
        x1 = max(q[0] + f * r / q[2] for q, r in uv) + pad
        y0 = min(q[1] - f * r / q[2] for q, r in uv) - pad
        y1 = max(q[1] + f * r / q[2] for q, r in uv) + pad
        x0, x1 = (int(min(max(v, 0), self.w)) for v in (x0, x1))
        y0, y1 = (int(min(max(v, 0), self.h)) for v in (y0, y1))
        return (x0, y0, x1, y1) if x1 - x0 > 3 and y1 - y0 > 3 else None


def keyframe_ball(ball, shot, times, fps):
    sc = bpy.context.scene
    sc.render.fps = round(fps)
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = EXPOSURE_S * fps
    ball.animation_data_clear()
    ball.rotation_mode = "XYZ"
    for i, t in enumerate(times):
        p, s = flight(shot, t)
        ball.location = p
        ball.rotation_euler = (min(s, 2.6) * 21.0, 0.4, 0.7)  # backspin
        ball.keyframe_insert("location", frame=i)
        ball.keyframe_insert("rotation_euler", frame=i)
    for layer in ball.animation_data.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for fc in bag.fcurves:
                    for k in fc.keyframe_points:
                        k.interpolation = "LINEAR"


def camera_look(img, rng, color):
    """What the goal cameras send: black and white, a little soft, a little noisy."""
    g = (img if color else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 0.6)
    g += rng.normal(0, 1.0, g.shape).astype(np.float32) * (1.0 + g / 170)
    g = np.clip(g, 0, 255).astype(np.uint8)
    return g if color else cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def encode(path, frames, fps, crf, codec):
    h, w = frames[0].shape[:2]
    args = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
            "-i", "-", "-pix_fmt", "yuv420p", *codec, *crf, "-movflags", "+faststart", str(path)]
    subprocess.run(args, input=b"".join(f.tobytes() for f in frames), check=True)


def film(ball, to_sun, shot, view, samples, plates):
    """All the frames for one camera. Only the ball moves, so only it is re-rendered."""
    wide = view == "wide"
    cam, project = wide_camera() if wide else rig_camera(view)
    fps = WIDE_FPS if wide else FPS
    if wide:
        t0 = -shot.from_y / shot.speed - 0.25
        times = np.arange(t0, 1.7, 1 / fps)
    else:
        times = np.arange(round(CLIP_S * fps)) / fps - CROSS_S
    keyframe_ball(ball, shot, times, fps)
    st = Studio(cam, project, WIDE_W if wide else W, WIDE_H if wide else H, EXPOSURE_EV)
    if view not in plates:
        ball.hide_render = True
        plates[view] = st.shoot(0, samples * 3)
        ball.hide_render = False
    plate = plates[view]
    frames = []
    for i, t in enumerate(times):
        img = plate.copy()
        ends = [flight(shot, t + d)[0] for d in (-EXPOSURE_S, EXPOSURE_S)]
        regions = [st.region([(p, BALL_R) for p in ends], 8)]
        if wide:
            ground = [p - to_sun * (p.z / to_sun.z) for p in ends]
            regions.append(st.region([(p, 0.3) for p in ground], 8))
        for r in filter(None, regions):
            x0, y0, x1, y1 = r
            part = st.shoot(i, samples, r)
            img[y0:y0 + part.shape[0], x0:x0 + part.shape[1]] = part
        frames.append(img)
    bpy.data.objects.remove(cam)
    return frames, fps


def post_marks(side):
    """Two points up the middle of the far post, and of the near one."""
    _, project = rig_camera(side)
    s = -1 if side == "left" else 1

    def visible(px):
        hs = [z for z in np.arange(LENS_H + 0.2, POST_TOP, 0.02)
              if (q := project((px, 0, z))) and 12 <= q[0] <= W - 12 and 12 <= q[1] <= H - 12]
        return [[round(v) for v in project((px, 0, z))[:2]] for z in (hs[0], hs[-1])]

    far, near = visible(-s * POST_X), visible(s * POST_X)
    # Marked low on the post, just out of shot: it fixes the line better, and the
    # replay's net (spaced from this mark) doesn't cover the picture
    near[0] = [round(v) for v in project((s * POST_X, 0, LENS_H + 0.14))[:2]]
    return far, near


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shot", default="all", choices=[*SHOTS, "all"])
    ap.add_argument("--view", default="rig", choices=["rig", "wide"], help="goal cameras, or one from the pitch")
    ap.add_argument("--out", type=Path, default=ROOT / "samples")
    ap.add_argument("--samples", type=int, default=48, help="lower is faster and grainier")
    ap.add_argument("--color", action="store_true", help="keep the goal cameras in colour (the real ones are black and white)")
    ap.add_argument("--still", type=Path, help="render one picture as the ball crosses, and stop")
    ap.add_argument("--side", default="left", choices=["left", "right"], help="camera for --still")
    args = ap.parse_args()

    ball, to_sun, leaf = build_scene()
    if args.view == "wide":
        grass_blades(-7.5, 25.0, leaf)
    plates: dict[str, np.ndarray] = {}
    names = list(SHOTS) if args.shot == "all" else [args.shot]

    if args.still:
        view = "wide" if args.view == "wide" else args.side
        cam, project = wide_camera() if view == "wide" else rig_camera(view)
        keyframe_ball(ball, SHOTS[names[0]], [-0.02, 0.0, 0.02], 50)
        w, h = (WIDE_W, WIDE_H) if view == "wide" else (W, H)
        cv2.imwrite(str(args.still), Studio(cam, project, w, h, EXPOSURE_EV).shoot(1, args.samples))
        return 0

    for name in names:
        shot = SHOTS[name]
        if args.view == "wide":
            args.out.mkdir(parents=True, exist_ok=True)
            frames, fps = film(ball, to_sun, shot, "wide", args.samples, plates)
            encode(args.out / f"pitch_{name}.mp4", frames, fps, ["-crf", "18"], ["-c:v", "libx264"])
            continue
        folder = args.out / f"demo_pitch_{name}"
        folder.mkdir(parents=True, exist_ok=True)
        for side in ("left", "right"):
            rng = np.random.default_rng(len(name) + (side == "right"))
            frames, fps = film(ball, to_sun, shot, side, args.samples, plates)
            seen = [cv2.rotate(camera_look(f, rng, args.color), cv2.ROTATE_90_CLOCKWISE) for f in frames]
            encode(folder / f"{side}.mp4", seen, fps, ["-b:v", "5M"], ["-c:v", "mpeg4", "-tag:v", "mp4v"])
        write_notes(folder, name, shot)
    return 0


def write_notes(folder, name, shot):
    n = round(CLIP_S * FPS)
    (folder / "meta.json").write_text(json.dumps({
        "schema": 1,
        "source": "rendered",
        "rotate_deg": 270, "rotate_left_deg": 270, "rotate_right_deg": 270,
        "flip_left": False, "flip_right": False,
        "fps": FPS, "n_frames": n, "duration_s": CLIP_S,
        "gaa_goal": True,
        "expected_call": shot.call.upper(),
        "geometry_trusted": True,
        "crossing_xyz": [shot.x, shot.height, 0.0],
        "crossing_frame": round(CROSS_S * FPS),
    }, indent=2) + "\n")
    (folder / "expected.json").write_text(json.dumps({
        "call": shot.call, "source": "tools/render_pitch_demo.py", "note": f"Rendered: {shot.about}",
    }, indent=2) + "\n")
    (far_l, near_l), (far_r, near_r) = post_marks("left"), post_marks("right")
    (folder / "plane.json").write_text(json.dumps({"clicks": {
        "far_left": far_l, "far_right": far_r, "near_left": near_l, "near_right": near_r,
    }, "image_width": W, "image_height": H, "v_angle_deg": TILT}, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
