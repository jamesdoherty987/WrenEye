#!/usr/bin/env python3
"""
Render the outdoor demo clips: a full-size GAA pitch, seen by the goal cameras.

Computer-generated (Blender), so where the ball crosses is known exactly. The two
cameras stand where the app expects them on a 6.5 m goal: clamped to the posts at
the crossbar, 5 cm behind the line, looking up and across at the far post.

  pip install bpy opencv-python-headless      # its own environment, not the app's
  python tools/render_pitch_demo.py                       # every test shot still missing
  python tools/render_pitch_demo.py high_18 --again       # one again
  python tools/render_pitch_demo.py point wide            # clips for the demo list
  python tools/render_pitch_demo.py in_by_4 --look night --still /tmp/look.png

The shots, light and places are in pitch_shots.py. Where the ball goes is worked
out there, bounces included. Coordinates are Blender's: x right, y up the field,
z height. The app's X, Y, Z are x, z − LENS_H, y.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bpy
import cv2
import numpy as np
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pitch_shots import (  # noqa: E402
    BALL_R, BAR_H, DEMOS, FPS, HALF, LENS_H, LOOKS, POST_R, POST_TOP, POST_X, STOP_NET_Y, TESTS,
    Flight, Look, Shot, app_xyz, clip_times, fly,
)

ROOT = Path(__file__).resolve().parents[1]

# ── The cameras (must match the app's GAA settings) ──────────────────────────
BEHIND = 0.05
TILT = 62.0
W, H = 800, 1280        # as the app shows it; stored sideways like the camera sends it
FX = (W / 2) / math.tan(math.radians(47.3 / 2))
CLIP_S = 3.4            # length of a demo clip
CROSS_S = 1.9           # and when the ball reaches the line in it
WIDE_W, WIDE_H = 1280, 720
CAM_VIEW_W = 450        # each goal camera, upright, in view.mp4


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


def sky(world, look: Look):
    world.use_nodes = True
    n = Nodes(world.node_tree)
    bg = world.node_tree.nodes["Background"]
    direction = n.new("ShaderNodeTexCoord").outputs["Generated"]
    sep = n.new("ShaderNodeSeparateXYZ")
    n.link(direction, sep.inputs[0])
    if look.flat_sky:
        # An even sky, lighter towards the horizon
        up = n.math("POWER", n.math("SUBTRACT", 1.0, n.math("MAXIMUM", sep.outputs[2], 0.0)), 3.0)
        base = n.mix(up, tuple(0.85 * c for c in look.flat_sky), tuple(1.5 * c for c in look.flat_sky))
        light, dark = tuple(1.35 * c for c in look.flat_sky), 0.45
        strength = 1.0
    else:
        tex = n.new("ShaderNodeTexSky", sky_type="MULTIPLE_SCATTERING", sun_disc=look.sun_in_shot)
        tex.sun_elevation = math.radians(look.sun[0])
        tex.sun_rotation = math.radians(look.sun[1])
        tex.sun_size = math.radians(1.2)
        tex.sun_intensity = 0.03
        base, light, dark, strength = tex.outputs[0], look.cloud_color, 0.52, look.sky
    # Flat cloud layer: look-direction carried out to a plane overhead
    z = n.math("MAXIMUM", n.math("ADD", sep.outputs[2], 0.10), 0.03)
    uv = n.new("ShaderNodeCombineXYZ")
    n.link(n.math("DIVIDE", sep.outputs[0], z), uv.inputs[0])
    n.link(n.math("DIVIDE", sep.outputs[1], z), uv.inputs[1])
    uv.inputs[2].default_value = 3.7 + 5.0 * list(LOOKS.values()).index(look)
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
    lo, hi = look.clouds
    cover = n.ramp(shape, (lo, (0,) * 3), (hi, (1,) * 3))
    # Thick parts are greyer underneath
    shade = n.ramp(shape, (min(lo + 0.05, 0.98), (1.0, 1.0, 1.0)), (min(hi + 0.12, 0.99), (dark, dark * 1.05, dark * 1.12)))
    n.link(n.mix(cover, base, n.mix(1.0, shade, light, "MULTIPLY")), bg.inputs[0])
    bg.inputs[1].default_value = strength


def stand(at, facing, length, rows, roof, seats, concrete, steel, people):
    """Terraced seats with a crowd and a roof. `at` is the middle of the front row."""
    at, back = Vector(at), -Vector(facing).normalized()
    along = Vector((-back.y, back.x, 0))
    place = lambda a, d, z: at + along * a + back * d + Vector((0, 0, z))
    rng = np.random.default_rng(int(abs(at.x) + abs(at.y)))
    depth, rise, base = 0.85, 0.48, 1.4
    v, f = [], []
    for i in range(rows):
        z, d = base + i * rise, i * depth
        k = len(v)
        v += [place(-length / 2, d, z - rise if i else 0), place(length / 2, d, z - rise if i else 0), place(length / 2, d, z),
              place(-length / 2, d, z), place(length / 2, d + depth, z), place(-length / 2, d + depth, z)]
        f += [(k, k + 1, k + 2, k + 3), (k + 3, k + 2, k + 4, k + 5)]
    add_mesh("terrace", v, f, concrete)
    v, f, mats = [], [], []
    for i in range(rows):
        for a in np.arange(-length / 2 + 0.4, length / 2 - 0.3, 0.62):
            who = rng.random() < 0.72
            z, d = base + i * rise, i * depth + 0.3
            tall, lean = rng.uniform(0.62, 0.80), rng.uniform(-0.06, 0.06)
            parts = [(0.22, 0.0, 0.42, 0.16, 0)]                # the seat
            if who:                                             # shoulders narrower than hips, then a head
                parts = [(0.20, 0.0, tall, 0.13, int(rng.integers(2, len(people) + 1))), (0.085, tall + 0.03, tall + 0.27, 0.09, 1)]
            for w, lo, hi, deep, mat in parts:
                k, top = len(v), 0.72 if hi - lo > 0.5 else 1.0
                v += [place(a + lean * (lo > 0) + sx * w * (top if z1 == hi else 1), d + sd * deep, z + z1)
                      for z1 in (lo, hi) for sx, sd in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                f += [(k, k + 1, k + 5, k + 4), (k + 4, k + 5, k + 6, k + 7), (k + 1, k + 2, k + 6, k + 5), (k + 3, k, k + 4, k + 7)]
                mats += [mat] * 4
    ob = add_mesh("crowd", v, f, [seats, *people])
    ob.data.polygons.foreach_set("material_index", mats)
    if roof:
        top, d1 = base + rows * rise + 5.5, rows * depth + 1
        back_wall = [place(-length / 2, d1, 0), place(length / 2, d1, 0), place(length / 2, d1, top), place(-length / 2, d1, top)]
        add_mesh("back", back_wall, [(0, 1, 2, 3)], concrete)
        slab = [place(a, d, top + (1.6 if d < 0 else 0) + t) for t in (0, 0.35) for a, d in ((-length / 2, -2.0), (length / 2, -2.0), (length / 2, d1), (-length / 2, d1))]
        add_mesh("roof", slab, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], steel)
        for a in np.linspace(-length / 2, length / 2, max(3, round(length / 9))):
            tube(place(a, d1 - 1.5, 0), place(a, d1 - 1.5, top), 0.16, steel, n=12)
            tube(place(a, d1 - 1.5, top - 3.0), place(a, -1.6, top + 1.4), 0.09, steel, n=8)


def houses(rng, brick, slate, glass):
    """Two rows of gabled houses, flats, and a church spire on the end line."""
    for x0, x1, y in ((-72, 72, -27), (-80, 80, -44)):
        x = x0
        while x < x1:
            w, h, d = rng.uniform(7, 10), rng.uniform(5.2, 6.6), 8
            m = brick[int(rng.integers(len(brick)))]
            box((x, y - d, 0), (x + w, y, h), m)
            r = h + rng.uniform(2.4, 3.2)
            v = [(x - 0.2, y + 0.3, h), (x + w + 0.2, y + 0.3, h), (x + w + 0.2, y - d - 0.3, h), (x - 0.2, y - d - 0.3, h),
                 (x - 0.2, y - d / 2, r), (x + w + 0.2, y - d / 2, r)]
            add_mesh("gable", v, [(0, 1, 5, 4), (2, 3, 4, 5), (1, 2, 5), (3, 0, 4)], slate)
            box((x + 0.8, y - d / 2 - 0.4, r - 1.2), (x + 1.7, y - d / 2 + 0.4, r + 0.9), m)
            for wx in (0.22, 0.68):
                for wz in (1.0, 3.6):
                    box((x + wx * w - 0.55, y, wz), (x + wx * w + 0.55, y + 0.05, wz + 1.2), glass)
            x += w + rng.choice([0.0, 0.0, 2.5])
    stone = brick[0]
    box((40, 2.5, 0), (46, 8.5, 19), stone)
    add_mesh("spire", [(39.7, 2.2, 19), (46.3, 2.2, 19), (46.3, 8.8, 19), (39.7, 8.8, 19), (43, 5.5, 39)],
             [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], slate)
    box((-54, -9, 0), (-42, 9, 27), brick[1])
    for z in np.arange(1.5, 26, 3.0):
        for y in np.arange(-7.6, 8, 2.6):
            box((-42.0, y - 0.7, z), (-41.95, y + 0.7, z + 1.4), glass)


def build_scene(look: Look):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.world = bpy.data.worlds.new("sky")
    sky(sc.world, look)
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = look.sun_power
    sun.data.angle = math.radians(25 if look.flat_sky else 0.6)
    sun.data.color = look.sun_color
    el, az = (math.radians(v) for v in look.sun)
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
    lamp = material("lamp", (0.75, 0.78, 0.8), 0.15, Metallic=0.0 if look.lights else 0.6,
                    Emission_Color=(1.0, 0.96, 0.88, 1), Emission_Strength=60.0 * look.lights)
    if look.lights:
        for lx, ly in ((-37, 3), (37, 3), (-46, 62), (46, 62), (-30, -24), (30, -24)):
            data = bpy.data.lights.new("flood", "SPOT")
            data.energy = 60000 * look.lights
            data.spot_size, data.spot_blend = math.radians(100), 0.6
            data.shadow_soft_size = 0.8
            data.color = (1.0, 0.96, 0.89)
            ob = bpy.data.objects.new("flood", data)
            ob.location = (lx, ly, 23.0)
            ob.rotation_euler = (ob.location - Vector((0, 14, 6))).to_track_quat("Z", "Y").to_euler()
            bpy.context.collection.objects.link(ob)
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

    stadium, town = look.place == "stadium", look.place == "town"
    if stadium:
        rng = np.random.default_rng(2)
        seats = material("seats", (0.015, 0.06, 0.20), 0.6)
        people = [material(f"shirt{i}", c, 0.8) for i, c in enumerate((
            (0.42, 0.25, 0.17), (0.38, 0.38, 0.37), (0.28, 0.03, 0.03), (0.02, 0.10, 0.04), (0.36, 0.26, 0.05), (0.025, 0.035, 0.10),
            (0.05, 0.045, 0.045), (0.12, 0.12, 0.13), (0.03, 0.03, 0.035)))]
        roof = material("roof", (0.50, 0.52, 0.54), 0.5)
        stand((0, -17, 0), (0, 1, 0), 84, 22, True, seats, concrete, roof, people)
        stand((-50, 30, 0), (1, 0, 0), 92, 30, True, seats, concrete, roof, people)
        stand((50, 30, 0), (-1, 0, 0), 92, 30, True, seats, concrete, roof, people)
    elif town:
        houses(np.random.default_rng(5),
               [material("stone", (0.30, 0.28, 0.25), 0.9), material("render", (0.52, 0.49, 0.42), 0.9), material("brick", (0.26, 0.10, 0.06), 0.9)],
               material("slate", (0.06, 0.065, 0.075), 0.7),
               material("glass", (0.05, 0.06, 0.07), 0.1, Emission_Color=(1.0, 0.75, 0.4, 1), Emission_Strength=0.25))
    elif look.place == "club":
        for i in range(7):
            box((-58 - i * 0.8, 18, 0), (-57.2 - i * 0.8, 62, 0.45 * (i + 1)), concrete)
        for py in np.linspace(18, 62, 9):
            tube((-62.5, py, 0), (-62.5, py, 7.2), 0.10, green)
        sheet([(-55.5, 17, 7.6), (-55.5, 63, 7.6), (-64, 63, 6.6), (-64, 17, 6.6)], green)

    # Trees
    bark = material("bark", (0.10, 0.075, 0.05), 0.95)
    leaves = [
        leaf_material("ash", (0.035, 0.085, 0.015), (0.085, 0.165, 0.030)),
        leaf_material("sycamore", (0.022, 0.060, 0.012), (0.060, 0.120, 0.022)),
    ]
    kinds = [] if look.place in ("stadium", "open") else [tree_mesh(i, leaves[i % 2], bark) for i in range(5)]
    rng = np.random.default_rng(7)
    spots = [(px + rng.uniform(-2, 2), rng.uniform(-30, -23), rng.uniform(0.75, 1.2)) for px in np.arange(-85, 86, 6.0)]
    spots += [(px + rng.uniform(-3, 3), rng.uniform(-46, -36), rng.uniform(1.0, 1.45)) for px in np.arange(-100, 101, 8.0)]
    for s in (-1, 1):
        spots += [(s * rng.uniform(68, 78), py + rng.uniform(-2, 2), rng.uniform(0.8, 1.3)) for py in np.arange(-22, 110, 7.0)]
    # Big ones by the end line: these are what the goal cameras see low in the frame
    spots += [(27, -13, 1.45), (35, -16, 1.5), (-27, -13, 1.45), (-54, 13, 1.7), (54, 14, 1.7)]
    if stadium or look.place == "open":
        spots = []
    elif town:  # a few in the gardens
        spots = [(px, -23.5, rng.uniform(0.35, 0.55)) for px in np.arange(-60, 61, 17.0)]
    # Hedge, and hills far off
    hedge = hedge_mesh(leaves[1])
    for px in [] if stadium else np.arange(-96, 97, 8.0):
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

    if look.mist:
        air = bpy.data.materials.new("mist")
        air.use_nodes = True
        t = air.node_tree
        vol = t.nodes.new("ShaderNodeVolumeScatter")
        vol.inputs["Density"].default_value = look.mist
        vol.inputs["Color"].default_value = (0.95, 0.96, 1.0, 1)
        t.links.new(vol.outputs[0], t.nodes["Material Output"].inputs["Volume"])
        t.nodes.remove(t.nodes["Principled BSDF"])
        box((-250, -250, -0.5), (250, 250, 45), air)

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
    grass_blades(*WIDE_AT[:2], leaves[0])
    return ball, to_sun


# ── Cameras ──────────────────────────────────────────────────────────────────
def rig_camera(side: str):
    s = -1 if side == "left" else 1
    t = math.radians(TILT)
    fwd = Vector((-s * math.cos(t), 0, math.sin(t)))
    right = fwd.cross(Vector((0, 0, 1))).normalized()
    return add_camera(Vector((s * HALF, -BEHIND, LENS_H)), fwd, right, FX, W, H)


WIDE_AT = (-7.5, 25.0, 1.75)


def wide_camera(high: bool):
    """From the pitch. Tipped back and zoomed out for the very high ones."""
    at, to = Vector(WIDE_AT), Vector((0.3, 0, 11.0 if high else 5.9))
    fwd = (to - at).normalized()
    return add_camera(at, fwd, fwd.cross(Vector((0, 0, 1))).normalized(), 640.0 if high else 1080.0, WIDE_W, WIDE_H)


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

    # The same camera for the app: 3×4, from its X, Y, Z to pixels
    rows = np.array([right, -up, fwd]) @ np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
    t = rows @ -np.array([at.x, at.z - LENS_H, at.y])
    project.P = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]) @ np.column_stack([rows, t])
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
            # A quarter pixel over, so rounding down can't move or shrink it
            r.border_min_x, r.border_max_x = ((v + 0.25) / self.w for v in (x0, x1))
            r.border_min_y, r.border_max_y = ((self.h - v + 0.25) / self.h for v in (y1, y0))
        self.sc.frame_set(frame)
        r.filepath = str(self.tmp / "out.png")
        bpy.ops.render.render(write_still=True)
        return cv2.imread(r.filepath, cv2.IMREAD_UNCHANGED if r.film_transparent else cv2.IMREAD_COLOR)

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


def keyframe_ball(ball, flight: Flight, times, shutter):
    sc = bpy.context.scene
    sc.render.fps = round(FPS)
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = shutter * FPS
    ball.animation_data_clear()
    ball.rotation_mode = "XYZ"
    for i, t in enumerate(times):
        ball.location = flight.at(t)
        ball.rotation_euler = (min(max(t, 0), 2.6) * 21.0, 0.4, 0.7)  # backspin
        ball.keyframe_insert("location", frame=i)
        ball.keyframe_insert("rotation_euler", frame=i)
    for layer in ball.animation_data.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for fc in bag.fcurves:
                    for k in fc.keyframe_points:
                        k.interpolation = "LINEAR"


def draw_birds(img, project, n, i, w):
    """Dark flapping birds crossing behind the goal. The same ones in every view."""
    rng = np.random.default_rng(11)
    for _ in range(n):
        start = Vector((rng.uniform(-14, 14), rng.uniform(-9, 9), rng.uniform(13, 30)))
        v = Vector((rng.uniform(4, 9) * rng.choice([-1, 1]), rng.uniform(-6, 6), rng.uniform(-0.8, 1.2)))
        phase, span = rng.uniform(0, 6), rng.uniform(0.28, 0.5)
        at = start + v * (i / FPS - 1.0)
        side = v.cross(Vector((0, 0, 1))).normalized()
        flap = 0.75 * math.sin(phase + i * 0.55)
        ahead = v.normalized()
        pts = [at + ahead * 0.22, at + side * span + Vector((0, 0, flap * span)), at - ahead * 0.05,
               at - side * span + Vector((0, 0, flap * span)), at - ahead * 0.26]
        uv = [project(p) for p in (pts[0], pts[1], pts[2], pts[4], pts[2], pts[3])]
        if all(uv) and all(-50 < q[0] < w + 50 for q in uv):
            poly = np.array([[round(q[0] * 16), round(q[1] * 16)] for q in uv], np.int32)
            cv2.fillPoly(img, [poly], (38, 36, 34), cv2.LINE_AA, 4)


def draw_rain(img, rng):
    h, w = img.shape[:2]
    layer = np.zeros((h, w), np.uint8)
    for _ in range(int(w * h / 5200)):
        x, y, n = rng.uniform(0, w), rng.uniform(-60, h), rng.uniform(10, 42)
        cv2.line(layer, (int(x), int(y)), (int(x - n * 0.10), int(y + n)), int(rng.uniform(18, 70)), 1, cv2.LINE_AA)
    return cv2.add(img, cv2.merge([layer] * 3))


def bloom(img, amount):
    """Glow round anything burnt out: the sun, floodlights."""
    hot = cv2.GaussianBlur(np.where(img.min(2, keepdims=True) > 243, img, 0).astype(np.float32), (0, 0), 26)
    return np.clip(img + amount * hot, 0, 255).astype(np.uint8)


def camera_look(img, rng, look: Look, shot: Shot, i: int, color: bool):
    """What the goal cameras send: black and white, a little soft, a little noisy."""
    if shot.wobble:
        a = i / FPS * 2 * math.pi
        dx = shot.wobble * (math.sin(1.9 * a) + 0.5 * math.sin(5.3 * a + 1))
        dy = shot.wobble * 0.5 * math.sin(2.7 * a + 2)
        img = cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
    g = (img if color else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 0.6)
    g *= 1 + shot.flicker * math.sin(i * 2 * math.pi * 0.37)
    g += rng.normal(0, look.noise, g.shape).astype(np.float32) * (1.0 + g / 170)
    g = np.clip(g, 0, 255).astype(np.uint8)
    return g if color else cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def encode(path, frames, crf, *extra):
    h, w = frames[0].shape[:2]
    args = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS),
            "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), *extra,
            "-movflags", "+faststart", str(path)]
    subprocess.run(args, input=b"".join(f.tobytes() for f in frames), check=True)


def film(ball, to_sun, shot, flight, times, look, view, samples, plates):
    """All the frames for one camera. Only the ball moves, so only it is re-rendered."""
    wide = view.startswith("wide")
    cam, project = wide_camera(view == "wide_high") if wide else rig_camera(view)
    keyframe_ball(ball, flight, times, look.shutter)
    st = Studio(cam, project, WIDE_W if wide else W, WIDE_H if wide else H, look.exposure)
    if view not in plates:
        ball.hide_render = True
        plates[view] = st.shoot(0, samples if wide else samples * 2)
        ball.hide_render = False
    if wide:
        samples = max(6, samples // 2)  # the ball is small in it, and grass and trees are slow
    rng = np.random.default_rng(3)
    frames = []
    for i, t in enumerate(times):
        img = plates[view].copy()
        ends = [Vector(flight.at(t + d)) for d in (-look.shutter, look.shutter)]
        regions = [] if shot.no_ball else [st.region([(p, BALL_R) for p in ends], 8)]
        if wide and not shot.no_ball and look.sun_power > 1:
            regions.append(st.region([(p - to_sun * (p.z / to_sun.z), 0.3) for p in ends], 8))
        for r in filter(None, regions):
            x0, y0, _, _ = r
            part = st.shoot(i, samples, r)
            img[y0:y0 + part.shape[0], x0:x0 + part.shape[1]] = part
        if shot.birds:
            draw_birds(img, project, shot.birds, i, st.w)
        if look.lights or look.sun_in_shot:
            img = bloom(img, 0.9)
        frames.append(draw_rain(img, rng) if look.rain else img)
    bpy.data.objects.remove(cam)
    return frames, project


def post_marks(side):
    """Two points up the middle of the far post, and of the near one."""
    _, project = rig_camera(side)
    s = -1 if side == "left" else 1

    def visible(px):
        hs = [z for z in np.arange(LENS_H + 0.2, POST_TOP, 0.02)
              if (q := project((px, 0, z))) and 12 <= q[0] <= W - 12 and 12 <= q[1] <= H - 12]
        return [[float(v) for v in project((px, 0, z))[:2]] for z in (hs[0], hs[-1])]

    far, near = visible(-s * POST_X), visible(s * POST_X)
    # Marked low on the post, just out of shot: it fixes the line better, and the
    # replay's net (spaced from this mark) doesn't cover the picture
    near[0] = [float(v) for v in project((s * POST_X, 0, LENS_H + 0.14))[:2]]
    return far, near


def write_demo(folder, name, shot, flight):
    n = round(CLIP_S * FPS)
    (folder / "meta.json").write_text(json.dumps({
        "schema": 1,
        "source": "rendered",
        "rotate_deg": 270, "rotate_left_deg": 270, "rotate_right_deg": 270,
        "flip_left": False, "flip_right": False,
        "fps": FPS, "n_frames": n, "duration_s": CLIP_S,
        "gaa_goal": True,
        "expected_call": flight.call().upper(),
        "geometry_trusted": True,
        "crossing_xyz": app_xyz(flight.cross),
        "crossing_frame": round(CROSS_S * FPS),
    }, indent=2) + "\n")
    (folder / "expected.json").write_text(json.dumps({
        "call": flight.call(), "source": "tools/render_pitch_demo.py", "note": f"Rendered: {shot.about}",
    }, indent=2) + "\n")
    (folder / "plane.json").write_text(json.dumps(marks(), indent=2) + "\n")


def marks():
    (far_l, near_l), (far_r, near_r) = post_marks("left"), post_marks("right")
    exact = {"far_l": far_l, "far_r": far_r, "near_l": near_l, "near_r": near_r}
    whole = {k: [[round(v) for v in p] for p in pts] for k, pts in exact.items()}
    return {"clicks": {"far_left": whole["far_l"], "far_right": whole["far_r"], "near_left": whole["near_l"],
                       "near_right": whole["near_r"],
                       "exact": {k: [[round(v, 3) for v in p] for p in pts] for k, pts in exact.items()}},
            "image_width": W, "image_height": H, "v_angle_deg": TILT}


def write_test(folder, name, shot, flight, times, project):
    """shot.json: what the clip shows and the true flight, for scorejury/pitch_tests.py."""
    look = LOOKS[shot.look]
    pace = float(np.hypot(shot.speed, (shot.x - shot.from_x) * shot.speed / shot.from_y))
    if shot.drag:  # slower by the time it gets there
        pace = float(np.linalg.norm(flight.at(flight.aim_t - 0.1) - flight.at(flight.aim_t - 0.12)) / 0.02)
    crossed = flight.cross is not None and flight.call() != "no_cross" and not shot.no_ball
    (folder / "shot.json").write_text(json.dumps({
        "id": name, "title": shot.title, "about": shot.about, "group": shot.group,
        "look": shot.look, "look_title": look.title, "place": look.place,
        "speed_kmh": None if shot.no_ball else round(3.6 * pace),
        "call": "no_cross" if shot.no_ball else flight.call(),
        "limit": shot.limit, "no_ball": shot.no_ball,
        "fps": FPS, "frames": len(times),
        "cross": app_xyz(flight.cross) if crossed else None,
        "cross_frame": round((flight.cross_t - times[0]) * FPS, 2) if crossed else None,
        "path": [] if shot.no_ball else [app_xyz(flight.at(t)) for t in times],
        "post_top": round(POST_TOP - LENS_H, 3), "ground": -LENS_H,
        "view": {"size": [WIDE_W + 2 * CAM_VIEW_W, WIDE_H], "pitch": [0, 0, WIDE_W, WIDE_H],
                 "left": [WIDE_W, 0, CAM_VIEW_W, WIDE_H], "right": [WIDE_W + CAM_VIEW_W, 0, CAM_VIEW_W, WIDE_H],
                 "P": [[float(f"{v:.6g}") for v in row] for row in project.P]},
    }, separators=(",", ":")) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shots", nargs="*", help="ids from pitch_shots.py (default: every test shot)")
    ap.add_argument("--out", type=Path, help="default: samples/ for demos, samples/pitch_tests/ for tests")
    ap.add_argument("--look", choices=list(LOOKS), help="only shots in this light, or the light for --still")
    ap.add_argument("--samples", type=int, default=24, help="lower is faster and grainier")
    ap.add_argument("--color", action="store_true", help="keep the goal cameras in colour (the real ones are black and white)")
    ap.add_argument("--still", type=Path, help="render one picture as the ball crosses, and stop")
    ap.add_argument("--view", default="wide", choices=["wide", "wide_high", "left", "right"], help="camera for --still")
    ap.add_argument("--again", action="store_true", help="render clips that already exist too")
    args = ap.parse_args()

    known = {**TESTS, **DEMOS}
    unknown = [n for n in args.shots if n not in known]
    if unknown:
        ap.error(f"no shot called {', '.join(unknown)}")
    names = args.shots or list(TESTS)

    if args.still:
        shot = known[names[0]]
        look = LOOKS[args.look or shot.look]
        ball, _ = build_scene(look)
        flight = fly(shot)
        keyframe_ball(ball, flight, [flight.aim_t + k / FPS for k in (-1, 0, 1)], look.shutter)
        wide = args.view.startswith("wide")
        cam, project = wide_camera(args.view == "wide_high") if wide else rig_camera(args.view)
        w, h = (WIDE_W, WIDE_H) if wide else (W, H)
        img = Studio(cam, project, w, h, look.exposure).shoot(1, args.samples)
        img = bloom(img, 0.9) if look.lights or look.sun_in_shot else img
        cv2.imwrite(str(args.still), draw_rain(img, np.random.default_rng(0)) if look.rain else img)
        return 0

    if any(n in TESTS for n in names):
        tests = args.out or ROOT / "samples" / "pitch_tests"
        tests.mkdir(parents=True, exist_ok=True)
        (tests / "plane.json").write_text(json.dumps(marks(), indent=2) + "\n")
        (tests / "order.json").write_text(json.dumps({"shots": list(TESTS)}, indent=1) + "\n")
    for look_id in LOOKS if args.look is None else [args.look]:
        look, todo = LOOKS[look_id], []
        for name in names:
            demo = name in DEMOS
            folder = (args.out or ROOT / "samples" / ("" if demo else "pitch_tests")) / (f"demo_pitch_{name}" if demo else name)
            if known[name].look == look_id and (args.again or not (folder / ("meta.json" if demo else "shot.json")).is_file()):
                todo.append((name, demo, folder))
        if not todo:
            continue
        ball, to_sun = build_scene(look)
        plates: dict[str, np.ndarray] = {}
        for name, demo, folder in todo:
            shot, flight, began = known[name], fly(known[name]), time.time()
            times = flight.aim_t - CROSS_S + np.arange(round(CLIP_S * FPS)) / FPS if demo else clip_times(shot, flight)
            folder.mkdir(parents=True, exist_ok=True)
            cams = []
            for side in ("left", "right"):
                rng = np.random.default_rng(len(name) + (side == "right"))
                frames, _ = film(ball, to_sun, shot, flight, times, look, side, args.samples, plates)
                cams.append([camera_look(f, rng, look, shot, i, args.color) for i, f in enumerate(frames)])
                encode(folder / f"{side}.mp4", [cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE) for f in cams[-1]], 25)
            if demo:
                write_demo(folder, name, shot, flight)
                continue
            pitch, project = film(ball, to_sun, shot, flight, times, look, "wide_high" if shot.height > 9.8 else "wide", args.samples, plates)
            small = lambda f: cv2.resize(f, (CAM_VIEW_W, WIDE_H), interpolation=cv2.INTER_AREA)
            encode(folder / "view.mp4", [np.hstack([p, small(a), small(b)]) for p, a, b in zip(pitch, *cams)], 29, "-g", "30")
            write_test(folder, name, shot, flight, times, project)
            print(f"done {name}  {time.time() - began:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
