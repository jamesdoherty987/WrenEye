"""Lens calibration: the printed board, taking the pictures, and measuring a lens we know."""

import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from scorejury import lens_calib, web_api
from scorejury.charuco_board import (
    BoardConfig, board_is_current, detect_board, generate_board_image, save_board_png, solve_intrinsics_charuco,
)
from scorejury.demo_clip import LENS_PRACTICE
from scorejury.lens_calib import CamIntrinsics, LensStore
from scorejury.lens_capture import AUTO_CAPTURES, LensPictures, lens_difference

W, H = 800, 1280
K = np.array([[921.0, 0, 409], [0, 920.0, 631], [0, 0, 1]])
DIST = np.array([-0.18, 0.04, 0.0, 0.0, 0.0])
TRUE = CamIntrinsics("left", W, H, K, DIST)


@pytest.fixture(scope="module")
def through_lens():
    """Draws the printed board, held anywhere, as this lens sees it."""
    art = cv2.cvtColor(generate_board_image(px_per_square=60), cv2.COLOR_BGR2GRAY)
    h, w = art.shape
    size = np.array([w, h]) * BoardConfig().square_m / 60
    u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    rays = cv2.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2), K, DIST).reshape(H, W, 2)

    def draw(x, y, far, turn=0, nod=0, roll=0):
        R = cv2.Rodrigues(np.radians([nod, 0, 0.0]))[0] @ cv2.Rodrigues(np.radians([0, turn, 0.0]))[0] @ cv2.Rodrigues(np.radians([0, 0, roll * 1.0]))[0]
        mid = np.array([(x * W - K[0, 2]) / K[0, 0] * far, (y * H - K[1, 2]) / K[1, 1] * far, far])
        # Board pixels → rays, turned round to look up each picture pixel on the board
        M = np.column_stack([R[:, 0] * size[0] / w, R[:, 1] * size[1] / h, mid - R[:, 0] * size[0] / 2 - R[:, 1] * size[1] / 2])
        q = np.dstack([rays, np.ones((H, W))]) @ np.linalg.inv(M).T
        at = (q[..., :2] / q[..., 2:]).astype(np.float32)
        img = cv2.remap(art, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderValue=150)
        return cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 0.7), cv2.COLOR_GRAY2BGR)

    return draw


HELD = [
    (0.5, 0.5, 0.5), (0.35, 0.22, 0.5, 25, -20), (0.65, 0.22, 0.5, -25, -18), (0.5, 0.35, 0.42, 0, 32),
    (0.28, 0.45, 0.6, 34), (0.72, 0.45, 0.6, -34), (0.5, 0.6, 0.7, 12, -34, 12), (0.33, 0.7, 0.5, 20, 24),
    (0.67, 0.7, 0.5, -20, 26), (0.3, 0.85, 0.55, 26, 20), (0.7, 0.85, 0.55, -26, 22), (0.5, 0.8, 0.45, 4, -28),
    (0.5, 0.17, 0.6, -6, 30), (0.45, 0.48, 0.9, 30, -20, 20),
]


def test_every_marker_on_the_printed_board_can_be_read(tmp_path):
    png = save_board_png(tmp_path / "board.png")
    got = detect_board(cv2.imread(str(png)), draw=False)
    assert (got.n_markers, got.n_corners) == (35, 54)
    assert board_is_current(png)
    # Prints at its real size: 25 mm squares, on A4
    data = png.read_bytes()
    at = data.index(b"pHYs")
    px_m = int.from_bytes(data[at + 4:at + 8], "big")
    assert px_m == 240 / 0.025
    assert abs(cv2.imread(str(png)).shape[1] / px_m - 0.297) < 0.001


def test_an_old_board_is_made_again(tmp_path):
    png = save_board_png(tmp_path / "board.png")
    meta = png.with_suffix(".json")
    meta.write_text(json.dumps({k: v for k, v in json.loads(meta.read_text()).items() if k != "version"}))
    assert not board_is_current(png)


def test_a_known_lens_is_measured(through_lens):
    got = solve_intrinsics_charuco([through_lens(*p) for p in HELD], side="left")
    assert got.rms < 0.5
    assert abs(got.camera_matrix[0, 0] - 921) < 5
    assert lens_difference(got, TRUE) < 0.5


def test_pictures_are_taken_when_the_board_is_still_and_somewhere_new(through_lens):
    pics = LensPictures()
    a, b = through_lens(*HELD[0]), through_lens(*HELD[1])
    assert not pics.watch("left", a)      # not turned on
    pics.auto = True
    assert not pics.watch("left", a)      # may still be moving
    assert pics.watch("left", a)
    assert not pics.watch("left", a)      # nothing new
    assert pics.status()["note"]["left"] == "move"
    assert not pics.watch("left", b)      # moved
    assert pics.status()["note"]["left"] == "hold"
    assert pics.watch("left", b)
    blank = np.full((H, W, 3), 150, np.uint8)
    assert not pics.watch("left", blank)
    s = pics.status()
    assert s["captures"] == {"left": 2, "right": 0} and s["note"]["left"] == "search"
    assert 2 <= sum(s["covered"]["left"]) < 12 and not any(s["covered"]["right"])
    assert AUTO_CAPTURES > s["need"]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(lens_calib, "DEFAULT_CALIB_PATH", tmp_path / "lens.json")
    monkeypatch.setattr("scorejury.charuco_board.DEFAULT_CALIB_PATH", tmp_path / "lens.json")
    monkeypatch.setattr("scorejury.web_session.plane.PLANE_PATH", tmp_path / "plane.json")
    monkeypatch.setattr(lens_calib, "_STORE", None)
    with TestClient(web_api.app) as c:
        yield c
        c.post("/api/calib/practice?on=false")
    lens_calib.use_clip_lenses(None)
    lens_calib._STORE = None


def test_practising_leaves_the_real_lenses_alone(client, tmp_path):
    ok = client.post("/api/calib/practice?on=true").json()["data"]
    assert ok["practice"] and not (tmp_path / "lens.json").exists()
    session = web_api.SESSION
    assert session.demo_name == LENS_PRACTICE
    assert LENS_PRACTICE not in [d["name"] for d in client.get("/api/demos").json()["demos"]]
    used = session.use_measured_lens(CamIntrinsics("left", W, H, K, DIST, 0.2))
    assert used["practice"] and used["true_focal"] > 800
    assert lens_calib.load_lens_calib().left is not None     # straightens the practice picture
    assert not (tmp_path / "lens.json").exists()
    with pytest.raises(ValueError, match="practice clips"):  # there is no shot in it
        client.post("/api/action", json={"name": "arm"})
    client.post("/api/calib/practice?on=false")
    assert lens_calib.load_lens_calib().left is None


def test_measuring_a_lens_asks_for_the_posts_again(client, tmp_path):
    (tmp_path / "plane.json").write_text(json.dumps({"clicks": {}}))
    used = web_api.SESSION.use_measured_lens(CamIntrinsics("right", W, H, K, DIST, 0.2))
    assert used["mark_posts_again"] and (tmp_path / "lens.json").is_file()
    assert json.loads((tmp_path / "plane.json").read_text())["lens_changed"]


def test_made_clips_ignore_the_measured_lenses(client):
    lens_calib.save_lens_calib(LensStore(left=TRUE, right=TRUE))
    client.post("/api/source", json={"mode": "demo", "demo": "demo_pitch_point"})
    assert lens_calib.load_lens_calib().left is None
    client.post("/api/source", json={"mode": "demo", "demo": "demo_goal"})
    assert lens_calib.load_lens_calib().left is not None
