"""
The Call, checked against shots whose answer is known.

Each shot is a made-up flight, photographed by the same camera model the app
uses, so everything after ball detection runs for real.
"""

import math

import numpy as np
import pytest

from scorejury import event_pipeline as ev
from scorejury import stereo_config as cfg
from scorejury import stereo_plane_calib as plane
from scorejury.cam_angles import stereo_projs
from scorejury.ortho_view import build_scene
from scorejury.settings import AppSettings, apply_settings

W, H = 800, 1280


@pytest.fixture(autouse=True)
def _restore_settings():
    yield
    apply_settings(AppSettings())


def rig(gaa: bool, **changes):
    s = AppSettings(gaa_goal=gaa, **changes)
    s.baseline_m, s.behind_m = (6.5, 0.05) if gaa else (1.0, 0.02)
    apply_settings(s)
    pos_l, pos_r = (np.array(p) for p in cfg.camera_positions(s.baseline_m, s.behind_m))
    f = cfg.FOCAL_FX_SPEC
    P1, P2 = stereo_projs(
        None, pos_l=pos_l, pos_r=pos_r, nominal=(90.0, -90.0, 60.0),
        focal_l=f, focal_r=f, wh_l=(W, H), wh_r=(W, H),
    )
    return s, P1, P2, pos_l, pos_r


def seen(P, xyz, r):
    uv = plane.project_world(P, np.array(xyz, dtype=float))
    if uv is None or not (0 <= uv[0] < W and 0 <= uv[1] < H):
        return None
    half = 8.0
    return (uv[0], uv[1], 0.6, np.array([uv[0] - half, uv[1] - half, uv[0] + half, uv[1] + half]))


def shoot(gaa, x, *, z0=1.0, z1=-1.0, n=24, fps=17.0, y=None, **changes):
    """A ball flying straight through the goal line at `x` metres from the middle."""
    s, P1, P2, pos_l, pos_r = rig(gaa, **changes)
    y = y if y is not None else s.baseline_m * 1.6
    scale = s.baseline_m / 6.5 if gaa else 0.35
    path = [(x, y, z) for z in np.linspace(z0 * scale, z1 * scale, n)]
    dets = [
        ev.FrameDet(det_l=seen(P1, p, 0.11), det_r=seen(P2, p, 0.11)) for p in path
    ]
    assert sum(d.det_l is not None and d.det_r is not None for d in dets) >= 4, "bad test shot"
    result = ev.decide_from_dets(dets, P1, P2, pos_l, pos_r, s.baseline_m, fps=fps)
    return s, result


@pytest.mark.parametrize("gaa", [False, True])
def test_middle_is_a_point(gaa):
    _, r = shoot(gaa, 0.0)
    assert r.call is ev.EventCall.GOAL
    assert r.banner == "POINT"
    assert abs(r.crossing_xyz[0]) < 0.03


@pytest.mark.parametrize("side", [-1, 1])
def test_ball_touching_the_inside_of_a_post_is_off_the_post(side):
    _, r = shoot(True, side * (3.25 - 0.05))
    assert r.call is ev.EventCall.POST


@pytest.mark.parametrize("side", [-1, 1])
def test_ball_overlapping_a_thick_post_from_outside_is_not_wide(side):
    # A GAA post is 15 cm thick. This ball's edge is still 5 cm into it.
    x = 3.25 + 0.15 + 0.11 - 0.05
    s, r = shoot(True, side * x)
    assert r.call is ev.EventCall.POST
    assert build_scene(r, baseline_m=s.baseline_m, gaa=True)["summary"] == "Ball overlaps post"


@pytest.mark.parametrize("side", [-1, 1])
def test_ball_clear_outside_is_wide(side):
    s, r = shoot(True, side * (3.25 + 0.15 + 0.11 + 0.08))
    assert r.call is ev.EventCall.WIDE
    assert "outside post" in build_scene(r, baseline_m=s.baseline_m, gaa=True)["summary"]


def test_ball_size_setting_changes_the_call():
    # 8 cm from the post: a football (r 11 cm) clips it, a sliotar (r 3.5 cm) doesn't
    x = 0.5 - 0.08
    assert shoot(False, x)[1].call is ev.EventCall.POST
    assert shoot(False, x, ball_diameter_m=0.07)[1].call is ev.EventCall.GOAL


def test_ball_that_stops_short_is_still_in_play():
    _, r = shoot(False, 0.0, z0=2.0, z1=1.2)
    assert r.call is ev.EventCall.NO_CROSS
    assert r.crossing_xyz is None


def test_rebound_after_crossing_keeps_the_point():
    s, P1, P2, pos_l, pos_r = rig(False)
    zs = [*np.linspace(0.35, -0.25, 12), *np.linspace(-0.2, 0.35, 12)]
    dets = [
        ev.FrameDet(det_l=seen(P1, (0.0, 1.6, z), 0.11), det_r=seen(P2, (0.0, 1.6, z), 0.11))
        for z in zs
    ]
    r = ev.decide_from_dets(dets, P1, P2, pos_l, pos_r, s.baseline_m, fps=17.0)
    assert r.call is ev.EventCall.GOAL
    assert r.crossing_frame_i < 12


@pytest.mark.parametrize("fps", [17.0, 60.0])
def test_call_does_not_depend_on_frame_rate(fps):
    assert shoot(False, 0.0, n=round(24 * fps / 17.0), fps=fps)[1].call is ev.EventCall.GOAL


def test_confidence_falls_towards_the_post():
    clear = shoot(False, 0.0)[1].confidence
    tight = shoot(False, 0.5 - 0.11 - 0.01)[1]
    assert tight.call is ev.EventCall.GOAL
    assert tight.confidence < clear - 15


def test_scene_marks_the_crossing_frame():
    s, r = shoot(False, 0.0)
    cross = build_scene(r, baseline_m=s.baseline_m, gaa=False)["cross"]
    assert 0 <= cross["frame"] < r.n_frames
    assert math.isclose(cross["x"], r.crossing_xyz[0], abs_tol=1e-3)
