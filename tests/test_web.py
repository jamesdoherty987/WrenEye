"""The web API and session, run against temporary folders so no real data is touched."""

import json
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from scorejury import clip_catalog, labels_store, train_annot, web_api, web_session
from scorejury import stereo_plane_calib as plane

SAVED_ID = "hall__near_post_20261231_120000_goal"


def wait_for(check, seconds=20.0):
    end = time.time() + seconds
    while time.time() < end:
        if check():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    exports = tmp_path / "exports"
    saved, events = exports / "saved", exports / "events"
    for folder in (saved, events, tmp_path / "videos"):
        folder.mkdir(parents=True)
    monkeypatch.setattr(web_api, "SAVED_DIR", saved)
    monkeypatch.setattr(web_api, "EVENTS_DIR", events)
    monkeypatch.setattr(labels_store, "SAVED_DIR", saved)
    monkeypatch.setattr(labels_store, "LABELS_PATH", exports / "labels.json")
    monkeypatch.setattr(labels_store, "MANIFEST_PATH", tmp_path / "validation" / "manifest.json")
    monkeypatch.setattr(clip_catalog, "CATALOG_PATH", exports / "categories.json")
    monkeypatch.setattr(plane, "PLANE_PATH", exports / "plane.json")
    monkeypatch.setattr(web_session, "DEMO_PLANES", exports / "demo_planes")
    monkeypatch.setattr(web_session, "BALL_MODEL", tmp_path / "no_model.pt")
    monkeypatch.setattr(web_session, "save_event", lambda *a, **k: None)
    for name in ("RAW_DIR", "NEG_DIR", "YOLO_IMG", "YOLO_LBL", "ANNOT_DIR"):
        monkeypatch.setattr(train_annot, name, tmp_path / name.lower())
    monkeypatch.setattr(train_annot, "VIDEOS_DIR", tmp_path / "videos")
    monkeypatch.setattr(train_annot, "_meta_cache", {})
    return tmp_path


@pytest.fixture
def client(dirs):
    return TestClient(web_api.app, base_url="http://127.0.0.1:8787")


@pytest.fixture
def session(dirs):
    s = web_session.WebSession()
    s.add_viewer(1)
    yield s
    s.shutdown()


@pytest.fixture
def kept(dirs):
    folder = dirs / "exports" / "saved" / SAVED_ID
    folder.mkdir()
    for name in ("left.mp4", "right.mp4", "side_by_side.mp4"):
        (folder / name).write_bytes(b"x")
    (folder / "meta.json").write_text(json.dumps({
        "call": "goal", "outcome": "goal", "truth_label": "goal", "verdict": "correct",
        "call_correct": True, "title": "near post", "operator_note": "old note",
    }))
    return folder


def relabel(client, label, **body):
    r = client.put(f"/api/saved/{SAVED_ID}/label", json={"label": label, "source": "saved", **body})
    assert r.status_code == 200, r.text
    return next(x for x in client.get("/api/saved").json()["saved"] if x["id"] == SAVED_ID)


# —— who may talk to the app ——
def test_other_websites_are_refused(client):
    evil = {"origin": "https://evil.example"}
    assert client.get("/api/state", headers=evil).status_code == 403
    assert client.post("/api/logs/clear", headers=evil).status_code == 403
    with pytest.raises(Exception):  # noqa: B017 - starlette's own disconnect type
        with client.websocket_connect("/ws", headers={**evil, "host": "127.0.0.1:8787"}) as ws:
            ws.receive_json()


@pytest.mark.parametrize("origin", ["http://127.0.0.1:8787", "http://localhost:5173"])
def test_own_page_is_allowed(client, origin):
    assert client.get("/api/health", headers={"origin": origin}).status_code == 200


def test_host_name_pointed_at_this_computer_is_refused(client, monkeypatch):
    monkeypatch.setenv(web_api.LOCAL_ONLY_ENV, "1")
    assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 403
    assert client.get("/api/health").status_code == 200


def test_clip_ids_cannot_leave_the_folder(client, dirs):
    (dirs / "exports" / "meta.json").write_text("{}")
    r = client.put("/api/saved/%2e%2e/label", json={"label": "wide"})
    assert r.status_code >= 400
    assert (dirs / "exports" / "meta.json").read_text() == "{}"


# —— labels ——
def test_relabel_moves_the_clip_and_updates_its_verdict(client, kept):
    item = relabel(client, "wide", call_correct=False, note="new")
    assert (item["folder"], item["outcome"], item["verdict"]) == ("wide", "wide", "incorrect")
    assert item["note"] == "new"


def test_skipped_clip_lands_in_skipped(client, kept):
    assert relabel(client, "discard")["folder"] == "discard"


def test_note_and_verdict_can_be_cleared(client, kept):
    item = relabel(client, "goal", call_correct=None, note="")
    assert item["note"] == ""
    assert item["verdict"] == "unsure"


def test_damaged_label_file_is_set_aside_not_overwritten(client, kept):
    path = labels_store.LABELS_PATH
    path.write_text('{"labels": {"a": ')
    relabel(client, "wide")
    assert path.with_name("labels.json.broken1").read_text() == '{"labels": {"a": '
    assert SAVED_ID in json.loads(path.read_text())["labels"]


def test_sync_only_lists_shots_the_validator_can_run(client, kept, dirs):
    relabel(client, "goal")
    labels_store.set_label("event_x", "goal")
    labels_store.set_label("bird", "no_ball")
    out = client.post("/api/labels/sync-manifest", json={"ids": None}).json()["data"]
    assert (out["synced"], out["skipped"]) == (1, 2)
    shots = json.loads(labels_store.MANIFEST_PATH.read_text())["shots"]
    assert [s["id"] for s in shots] == [SAVED_ID]
    assert (labels_store.MANIFEST_PATH.parent / shots[0]["left"]).resolve() == kept / "left.mp4"


# —— ball labels ——
@pytest.fixture
def video(dirs):
    path = train_annot.VIDEOS_DIR / "v.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (64, 48))
    for i in range(12):
        out.write(np.full((48, 64, 3), i * 20, np.uint8))
    out.release()
    return "v.mp4"


def test_bad_box_keeps_the_old_label(client, video):
    url = f"/api/train/videos/{video}/frame/3/label"
    box = {"x": 0.2, "y": 0.2, "w": 0.2, "h": 0.2}
    assert client.post(url, json={"action": "ball", "box": box}).status_code == 200
    images = list(train_annot.YOLO_IMG.iterdir())
    assert len(images) == 1
    assert client.post(url, json={"action": "ball", "box": {**box, "w": 0}}).status_code == 400
    assert list(train_annot.YOLO_IMG.iterdir()) == images
    assert client.get(f"/api/train/videos/{video}/labels").json()["counts"]["ball"] == 1


def test_frames_are_right_in_any_order(video):
    for i in (0, 1, 2, 7, 3, 4, 11, 0):
        frame, _ = train_annot.read_frame(video, i)
        assert abs(float(frame.mean()) - i * 20) < 6, i


# —— marking the posts ——
FAR, NEAR = [(300, 1000), (330, 500)], [(390, 60), (385, 20)]


def tap_all(s, far=FAR, near=NEAR):
    for side in "LR":
        for x, y in (*far, *near):
            s.align_click({"side": side, "x": x, "y": y})


def open_demo(s, name="demo_goal"):
    s.set_source("demo", name)
    assert wait_for(lambda: s.snapshot()["has_frames"])


def test_first_ever_marking_can_be_saved(session):
    """Used to dead-end: Save stayed off until posts had been saved once before."""
    open_demo(session)
    assert not session.aligned
    session.align_start()
    tap_all(session)
    assert session.snapshot()["align_step"]["done"]
    session.align_save()
    assert session.aligned


def test_undo_takes_back_one_tap(session):
    open_demo(session)
    session.align_start()
    session.align_click({"side": "L", "x": 300, "y": 1000})
    session.align_click({"side": "L", "x": 330, "y": 500})
    state = session.align_undo()
    assert state["align_counts"]["far_l"] == 1
    assert state["align_step"]["point"] == "TOP"


def test_start_over_keeps_the_saved_posts(session):
    open_demo(session)
    session.align_start()
    tap_all(session)
    session.align_save()
    session.align_start()
    session.align_reset()
    assert session.close_call()["aligned"]


def test_demo_posts_never_replace_the_real_ones(session):
    plane.PLANE_PATH.write_text('{"mine": true}')
    open_demo(session)
    session.align_start()
    tap_all(session)
    session.align_save()
    assert plane.PLANE_PATH.read_text() == '{"mine": true}'
    open_demo(session, "demo_post")  # has no marks of its own
    assert session.plane_snap == {"mine": True}


def test_pitch_demo_brings_its_own_posts_and_goal_size(session):
    plane.PLANE_PATH.write_text('{"mine": true}')
    open_demo(session, "demo_pitch_point")
    assert session.aligned and "clicks" in session.plane_snap
    assert (session._rig().gaa_goal, session._rig().baseline_m) == (True, 6.5)
    open_demo(session, "demo_goal")  # the small rig goes back to the settings
    assert session._rig() == web_session.get_settings()
    assert not session._rig().gaa_goal


def test_rotating_a_camera_flags_old_posts(session):
    session.mode = "local"
    session.plane_snap = {"orient": session._orient_key()}
    assert not session.snapshot()["posts_stale"]
    session._orient = web_session.cam_orient.cycle_side(session._orient, "left")
    assert session.snapshot()["posts_stale"]


# —— running a demo ——
def test_demo_without_a_model_is_marked_as_an_example(session):
    open_demo(session, "demo_goal")
    session.arm()
    assert wait_for(lambda: session.phase == "replay")
    call = session.snapshot()["call"]
    assert call["example"] and call["confidence"] == 0


def test_pitch_demo_is_called_without_a_model(session):
    open_demo(session, "demo_pitch_post")
    session.arm()
    assert wait_for(lambda: session.phase == "replay", 60)
    call = session.snapshot()["call"]
    assert call["call"] == "post" and not call["example"]


def test_cancelled_check_does_not_pop_up_later(session):
    open_demo(session)
    session.arm()
    assert session.phase == "deciding"
    session.close_call()
    session._decide_thread.join(20)
    assert session.phase == "watching"
    assert wait_for(lambda: session.snapshot()["has_frames"])


def test_opening_another_demo_while_checking_wins(session):
    open_demo(session)
    session.arm()
    first = session._decide_thread
    open_demo(session, "demo_post")
    first.join(20)
    assert (session.phase, session.demo_name) == ("watching", "demo_post")


def test_replay_runs_at_the_speed_it_happened(session):
    open_demo(session)
    session.arm()
    assert wait_for(lambda: session.phase == "replay")
    session.replay_control("speed", 1.0)
    session.replay_control("seek", 0)
    session.replay_control("play")
    started = time.perf_counter()
    time.sleep(1.5)
    moved, took = session.call.frame_i, time.perf_counter() - started
    assert moved / took == pytest.approx(session.call.clip_fps, rel=0.2)


def test_play_at_the_end_starts_again(session):
    open_demo(session)
    session.arm()
    assert wait_for(lambda: session.phase == "replay")
    session.replay_control("seek", 10_000)
    session.replay_control("play")
    assert session.call.playing and session.call.frame_i < 5


def test_frames_message_layout():
    msg = web_api.pack_frames(b"left", b"rightside")
    n = int.from_bytes(msg[:4], "big")
    assert (msg[4:4 + n], msg[4 + n:]) == (b"left", b"rightside")


def test_socket_sends_pictures_only_when_asked(client):
    with client.websocket_connect("/ws", headers={"host": "127.0.0.1:8787"}) as ws:
        assert {ws.receive_json()["type"] for _ in range(2)} == {"state", "logs"}
        ws.send_json({"type": "frames", "on": True})
        while True:
            msg = ws.receive()
            if msg.get("bytes") is not None:
                break
        assert len(msg["bytes"]) >= 4
