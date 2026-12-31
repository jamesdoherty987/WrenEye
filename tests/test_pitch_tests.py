"""Finding the ball by movement, and runs of the made pitch shots."""

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from wreneye import one_camera, pitch_tests, web_api
from wreneye.motion_finder import MotionFinder

SHOT = "fast_middle"


def _clip(centre, n=90, flicker=0.0):
    """A noisy grey sky with a dark ball that is at centre(i), or nowhere."""
    rng = np.random.default_rng(1)
    sky = cv2.GaussianBlur(rng.normal(150, 60, (320, 200)).astype(np.float32), (0, 0), 20) + 20
    out = []
    for i in range(n):
        f = sky.copy()
        if at := centre(i):
            cv2.circle(f, at, 9, 70.0, -1, cv2.LINE_AA)
        f = f * (1 + flicker * np.sin(i)) + rng.normal(0, 2.5, f.shape)
        out.append(cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))
    return out


@pytest.mark.parametrize("flicker", [0.0, 0.1])
def test_finder_follows_a_moving_ball(flicker):
    where = lambda i: (20 + 4 * (i - 30), 250 - 3 * (i - 30)) if 30 <= i < 70 else None
    empty = _clip(lambda i: None)
    finder = MotionFinder(_clip(where, flicker=flicker), empty, fps=60)
    for i in range(90):
        best = finder.boxes(0, i)[:1]
        assert not finder.boxes(1, i)
        if where(i) is None:
            assert not best
        else:
            assert best and np.hypot(best[0][0] - where(i)[0], best[0][1] - where(i)[1]) < 2.5


POS = [np.array([s * 3.25, 0.0, -0.05]) for s in (-1, 1)]


def _camera(side):
    """A goal camera as built: beside its post, looking across the goal and up."""
    tilt, across = np.radians(62), -side
    ahead = np.array([across * np.cos(tilt), np.sin(tilt), 0.0])
    right = np.array([0.0, 0.0, 1.0]) * across
    K = np.array([[914.0, 0, 400], [0, 914.0, 640], [0, 0, 1]])
    R = np.vstack([right, np.cross(ahead, right), ahead])
    pos = POS[side > 0]
    return K @ np.hstack([R, -(R @ pos)[:, None]])


P = [_camera(-1), _camera(1)]


def _flight(x, y, vx, vy, vz, seconds=0.35, size=1.0, noise=0.8):
    """What each camera sees of a ball crossing at (x, y): one list of boxes a side."""
    rng = np.random.default_rng(5)
    out = [[], []]
    for t in np.arange(-seconds, seconds, 1 / 60):
        at = np.array([x + vx * t, y + vy * t - 4.905 * t * t, vz * t])
        for k, side in enumerate((-1, 1)):
            if not one_camera.sees_ball(P[k], POS[k], at, (800, 1280), half=3.25, post_w=0.15, radius=0.11):
                out[k].append(None)
                continue
            u, v, w = P[k] @ np.append(at, 1)
            c = np.array([u, v]) / w + rng.normal(0, noise, 2)
            r = size * 914 * 0.11 / w
            out[k].append((c[0], c[1], 0.9, np.array([*(c - r), *(c + r)])))
    return out


def _lone(dets):
    return one_camera.one_camera_call(*dets, *P, *POS, half=3.25, post_w=0.15, radius=0.11, fps=60, wh=(800, 1280))


@pytest.mark.parametrize("size", [0.92, 1.0, 1.08])
def test_a_clear_wide_is_called_from_one_camera(size):
    dets = _flight(5.0, 11.0, 1.0, -3.0, -16.0, size=size)
    assert not any(dets[1])  # the right post hides it
    call, shot = _lone(dets)
    assert call == "wide" and abs(shot.x - 5.0) < 0.7


def test_a_wide_that_drifts_behind_the_post_is_called():
    dets = _flight(4.2, 9.6, 9.1, -0.4, -17.0)
    assert 3 <= sum(d is not None for d in dets[1]) < sum(d is not None for d in dets[0])
    call, shot = _lone(dets)
    assert call == "wide" and abs(shot.x - 4.2) < 0.1  # both had it for a while, so it's close


def test_one_camera_leaves_a_close_ball_uncalled():
    left, _ = _flight(3.5, 11.0, 0.5, -3.0, -16.0)
    assert _lone((left, [None] * len(left))) is None


def test_one_camera_does_not_trust_what_the_other_should_have_seen():
    left, right = _flight(0.5, 9.0, 0.5, -3.0, -16.0)
    assert any(right)
    assert _lone((left, [None] * len(left))) is None


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(pitch_tests, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(pitch_tests, "BALL_MODEL", tmp_path / "no_model.pt")
    monkeypatch.setattr(pitch_tests, "RUNNER", pitch_tests.Runner())
    return TestClient(web_api.app, base_url="http://127.0.0.1:8787")


def test_every_shot_has_what_the_page_needs(client):
    shots = client.get("/api/tests").json()["shots"]
    assert len(shots) >= 50
    assert {s["call"] for s in shots} == {"goal", "wide", "post", "no_cross"}
    for s in shots:
        folder = pitch_tests.shot_folder(s["id"])
        assert all((folder / f).is_file() for f in ("left.mp4", "right.mp4", "view.mp4")), s["id"]
        flight = pitch_tests.load_shot(s["id"])
        assert s["no_ball"] or len(flight["path"]) == s["frames"]
    assert client.get(f"/api/tests/shots/{SHOT}/thumb").content[:2] == b"\xff\xd8"


def test_a_run_is_scored_and_kept(client):
    assert client.post("/api/tests/run", json={"shots": [SHOT], "name": "Mine"}).status_code == 200
    assert client.post("/api/tests/run", json={"shots": [SHOT]}).status_code == 409  # one at a time
    pitch_tests.RUNNER.join()
    data = client.get("/api/tests").json()
    run = data["runs"][0]
    assert not data["runner"]["running"] and not data["runner"]["error"]
    assert (run["name"], run["finished"], run["finder"]) == ("Mine", True, "movement")
    assert (run["score"]["right"], run["score"]["shots"]) == (1, 1)
    assert run["results"][0]["cross_error_cm"] < 10
    track = client.get(f"/api/tests/runs/{run['id']}/{SHOT}").json()
    assert len(track["path"]) == len(track["boxes"]) == 138


def test_blind_spots_do_not_count():
    results = [
        {"limit": False, "right": True, "cross_error_cm": 2.0, "track_error_cm": 3.0},
        {"limit": False, "right": False, "cross_error_cm": None, "track_error_cm": None},
        {"limit": True, "right": False},
    ]
    s = pitch_tests.score(results)
    assert (s["right"], s["shots"], s["blind_spots"], s["cross_error_cm"]) == (1, 2, 1, 2.0)


@pytest.mark.parametrize("bad", ["..", "%2e%2e", "nope", "..%2f..%2fdemo_goal"])
def test_shots_and_runs_cannot_leave_their_folders(client, bad):
    assert client.get(f"/api/tests/shots/{bad}/video").status_code == 404
    assert client.get(f"/api/tests/runs/{bad}/{SHOT}").status_code == 404
    assert client.post("/api/tests/run", json={"shots": [bad]}).status_code == 409
