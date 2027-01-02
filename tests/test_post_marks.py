"""Moving the post marks onto the posts, on a picture where the posts are known."""

import json
from dataclasses import replace

import cv2
import numpy as np
import pytest

from scorejury import lens_calib, web_session
from scorejury import stereo_plane_calib as plane
from scorejury.demo_clip import get_demo
from scorejury.post_marks import far_width, snap_marks
from scorejury.settings import get_settings

K = np.array([[913.6, 0, 400], [0, 913.6, 640], [0, 0, 1.0]])
TAPS = {  # down the far post, and along the inner edge of the near one
    "far_l": [(393, 1262), (396, 815)], "near_l": [(449, 20), (404, 136)],
    "far_r": [(407, 1262), (404, 815)], "near_r": [(351, 20), (396, 136)],
}


@pytest.fixture
def clip(monkeypatch):
    monkeypatch.setattr(lens_calib, "_CLIP_LENSES", lens_calib.LensStore())
    folder = get_demo("demo_pitch_point").path
    frames = {}
    for side in ("left", "right"):
        cap = cv2.VideoCapture(str(folder / f"{side}.mp4"))
        frames[side[0]] = cv2.rotate(cap.read()[1], cv2.ROTATE_90_COUNTERCLOCKWISE)
        cap.release()
    return frames, json.loads((folder / "plane.json").read_text())


def cameras(clicks):
    s = replace(get_settings(), gaa_goal=True, baseline_m=6.5, behind_m=0.05)
    return web_session.rig_cameras({}, clicks, s, (800, 1280))[:2]


def error_cm(clicks, truth) -> float:
    """How far off balls at the line come out with these marks, in the middle of the pack."""
    P, T = cameras(clicks), cameras(truth)
    off = []
    for x in (-3.0, 0.0, 3.0):
        for y in (2.0, 5.0, 8.0):
            uv = [(t @ [x, y, 0, 1])[:2] / (t @ [x, y, 0, 1])[2] for t in T]
            got = cv2.triangulatePoints(*P, *(p.reshape(2, 1) for p in uv)).ravel()
            off.append(np.hypot(*(got[:2] / got[3] - (x, y))))
    return 100 * float(np.median(off))


def test_rough_taps_end_up_on_the_posts(clip):
    frames, data = clip
    truth = plane.ClickState()
    truth.load_dict(data["clicks"])
    rng, rough, snapped = np.random.default_rng(3), [], []
    for _ in range(4):
        tapped, moved = plane.ClickState(), plane.ClickState()
        for name, marks in TAPS.items():
            marks = (np.array(marks) + rng.normal(0, 2, (2, 2))).round().astype(int).tolist()
            setattr(tapped, name, marks)
            far = name.startswith("far")
            better = snap_marks(
                frames[name[-1]], marks, far=far,
                width=far_width(marks, K, 62, 6.5, 0.15) if far else None,
            )
            assert better is not None, name
            moved.set_exact(name, better)
        tapped.near_edges = moved.near_edges = True
        rough.append(error_cm(tapped, truth))
        snapped.append(error_cm(moved, truth))
    assert np.mean(rough) > 3 * np.mean(snapped)
    assert max(snapped) < 4


def test_nothing_to_hold_on_to_leaves_the_taps_alone():
    noise = np.random.default_rng(0).normal(120, 3, (1280, 800)).clip(0, 255).astype(np.uint8)
    for far in (True, False):
        assert snap_marks(noise, TAPS["far_l"], far=far, width=(20, 13)) is None


def test_exact_marks_survive_saving_but_not_a_new_tap():
    clicks = plane.ClickState()
    clicks.set_exact("far_l", [(393.27, 1262.0), (395.61, 815.0)])
    again = plane.ClickState()
    again.load_dict(json.loads(json.dumps(clicks.to_dict())))
    assert not again.near_edges
    assert again.exact("far_l") == [(393.27, 1262.0), (395.61, 815.0)]
    again.far_l[0] = (380, 1262)
    assert again.exact("far_l")[0] == (380, 1262)
    assert "exact" not in again.to_dict()
