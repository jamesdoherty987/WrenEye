"""Finding the ball by movement, and runs of the made pitch shots."""

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tools import flight_check
from scorejury import pitch_tests, web_api
from scorejury.flight_fit import Goal, judge, one_ball, visible
from scorejury.motion_finder import MotionFinder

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


GOAL = Goal(half=3.25, post_w=0.15, radius=0.11)


def _flight(x, y, vx, vy, vz, seconds=0.35, size=1.0, noise=0.8, hits=False):
    """
    What each camera sees of a ball crossing at (x, y): one list of boxes a side.
    With hits it meets the post there instead, and comes back out.
    """
    rng = np.random.default_rng(5)
    out = [[], []]
    for t in np.arange(-seconds, seconds, 1 / 60):
        way = -0.5 if hits and t > 0 else 1.0
        at = np.array([x + vx * t * way, y + vy * t - 4.905 * t * t, 0.17 * hits + vz * t * way])
        for k in (0, 1):
            if not visible(P[k], POS[k], at, (800, 1280), GOAL):
                out[k].append(None)
                continue
            u, v, w = P[k] @ np.append(at, 1)
            c = np.array([u, v]) / w + rng.normal(0, noise, 2)
            r = size * 914 * 0.11 / w
            out[k].append((c[0], c[1], 0.9, np.array([*(c - r), *(c + r)])))
    return out


def _judge(dets):
    return judge(*dets, *P, GOAL, fps=60, wh=(800, 1280))


@pytest.mark.parametrize("size", [0.92, 1.0, 1.08])
def test_a_clear_wide_is_called_from_one_camera(size):
    dets = _flight(5.0, 11.0, 1.0, -3.0, -16.0, size=size)
    assert not any(dets[1])  # the right post hides it
    got = _judge(dets)
    assert got.call == "wide" and abs(got.cross[0] - 5.0) < 3 * got.sigma
    assert got.sigma > 0.1  # and it knows that's a rough measurement


def test_a_wide_that_drifts_behind_the_post_is_called():
    dets = _flight(4.2, 9.6, 9.1, -0.4, -17.0)
    assert 3 <= sum(d is not None for d in dets[1]) < sum(d is not None for d in dets[0])
    got = _judge(dets)
    assert got.call == "wide" and abs(got.cross[0] - 4.2) < 0.1  # both had it for a while, so it's close


def test_one_camera_leaves_a_close_ball_uncalled():
    left, _ = _flight(3.5, 11.0, 0.5, -3.0, -16.0)
    assert _judge((left, [None] * len(left))).call == ""


def test_one_camera_does_not_trust_what_the_other_should_have_seen():
    left, right = _flight(0.5, 9.0, 0.5, -3.0, -16.0)
    assert any(right)
    assert _judge((left, [None] * len(left))).call == ""


def test_both_cameras_measure_the_crossing_closely():
    got = _judge(_flight(2.9, 5.0, 3.0, -2.0, -18.0))
    assert got.call == "goal" and got.confidence() >= 95
    assert np.hypot(got.cross[0] - 2.9, got.cross[1] - 5.0) < 0.02
    assert abs(got.speed - np.linalg.norm([3, 2, 18])) < 1.0


def test_a_ball_on_the_edge_is_not_called_with_confidence():
    got = _judge(_flight(3.14, 9.0, 1.0, -2.0, -18.0))
    assert got.confidence() < 80


@pytest.mark.parametrize("side", [-1, 1])
def test_a_ball_that_comes_back_off_a_post_is_not_a_point(side):
    """It passes between the posts on screen, which used to be enough for a point."""
    dets = _flight(side * 3.28, 4.5, side * 4.0, -3.0, -24.0, hits=True)
    got = _judge(dets)
    assert got.call == "post" and got.hit_post and got.cross is None


def test_one_camera_follows_a_ball_that_comes_back_off_a_post():
    dets = _flight(-3.28, 4.5, -4.0, -3.0, -24.0, hits=True)[1]
    at = one_ball(1, dets, P[1], GOAL, fps=60, wh=(800, 1280))
    assert at and len(at) == sum(d is not None for d in dets)


def test_a_ball_coming_out_from_behind_is_not_a_point():
    got = _judge(_flight(0.5, 6.0, 0.5, 1.0, 12.0))
    assert got.call in ("", "no_cross")


def test_flights_nobody_tuned_for():
    """Random kicks through the whole call: hardly any wrong, and none a mile off."""
    rows = [flight_check.check((99, i, 60.0, 0.8, 0.08, 0.0)) for i in range(150)]
    wrong = [r for r in rows if r["got"] not in (r["want"], "no_cross")]
    assert sum(r["got"] == r["want"] for r in rows) >= 0.87 * len(rows)
    assert len(wrong) <= 3 and all(r["gap"] is not None and r["gap"] < 5 for r in wrong)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(pitch_tests, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(pitch_tests, "BALL_MODEL", tmp_path / "no_model.pt")
    monkeypatch.setattr(pitch_tests, "RUNNER", pitch_tests.Runner())
    return TestClient(web_api.app, base_url="http://127.0.0.1:8787")


@pytest.mark.parametrize("marks", [0.5, 1.5])
def test_the_promised_distance_holds_when_the_posts_are_marked_a_little_off(marks):
    rows = [flight_check.check((7, i, 60.0, 0.8, 0.08, marks)) for i in range(80)]
    told = [r["off"] <= max(1.0, r["doubt"]) for r in rows if r["off"] is not None and r["doubt"] is not None]
    assert len(told) > 40 and np.mean(told) >= 0.9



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
