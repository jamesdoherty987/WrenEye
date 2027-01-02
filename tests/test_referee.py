"""Calls on a referee's watch: the real small server, asked over a real connection."""

import json
import threading
import time
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from scorejury import referee, web_api, web_session
from scorejury.event_pipeline import EventCall, EventResult


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    path = tmp_path / "referee.json"
    monkeypatch.setattr(referee, "STORE", path)
    monkeypatch.setattr(referee, "HOST", "127.0.0.1")
    return path


@pytest.fixture
def feed():
    f = referee.RefereeFeed()
    f.start()
    yield f
    f.stop()


def ask(feed, path="/calls", **params):
    params = {"code": feed.code, **params}
    return httpx.get(f"http://127.0.0.1:{feed.port}{path}", params=params, timeout=10, trust_env=False)


def test_off_until_turned_on(store):
    f = referee.RefereeFeed()
    f.resume()
    assert not f.on and not store.exists()
    f.publish("goal")  # nobody to tell
    assert f.latest()["calls"] == []


def test_a_waiting_watch_hears_a_call_at_once(feed):
    rev = ask(feed).json()["rev"]
    threading.Timer(0.5, lambda: feed.publish("wide", confidence=81.4)).start()
    started = time.monotonic()
    data = ask(feed, after=rev, wait=8).json()
    assert 0.4 < time.monotonic() - started < 2
    call = data["calls"][0]
    assert (call["call"], call["title"], call["confidence"], call["practice"]) == ("wide", "Wide", 81, False)
    assert data["rev"] != rev


def test_nothing_new_answers_when_the_wait_is_over(feed):
    rev = ask(feed).json()["rev"]
    started = time.monotonic()
    assert ask(feed, after=rev, wait=0.5).json()["rev"] == rev
    assert 0.4 < time.monotonic() - started < 3


def test_newest_first_and_only_the_last_few(feed):
    for call in ["goal"] * referee.CALLS_KEPT + ["post"]:
        feed.publish(call)
    calls = ask(feed).json()["calls"]
    assert len(calls) == referee.CALLS_KEPT and calls[0]["call"] == "post"


def test_code_is_needed_and_guessing_is_slowed(feed):
    for _ in range(referee.WRONG_CODES):
        assert ask(feed, code="nope").status_code == 403
    assert ask(feed, code="nope").status_code == 429
    assert ask(feed).status_code == 429  # even the right one, until the minute is up


def test_new_code_cuts_off_a_waiting_watch(feed):
    old, rev = feed.code, ask(feed).json()["rev"]
    threading.Timer(0.3, feed.new_code).start()
    r = ask(feed, code=old, after=rev, wait=8)
    assert r.status_code == 403 and "calls" not in r.json()


def test_only_the_calls_are_on_the_network(feed):
    assert "Scorejury" in ask(feed, "/").text
    for path in ("/api/state", "/api/frame/left", "/docs", "/openapi.json", "/ws"):
        assert ask(feed, path).status_code == 404


def test_counts_connected_devices(feed, monkeypatch):
    monkeypatch.setattr(referee, "GONE_AFTER_S", 0.3)
    ask(feed, device="a")
    ask(feed, device="b")
    assert feed.devices() == 2
    time.sleep(0.4)
    assert feed.devices() == 0


def test_comes_back_on_with_the_same_code(feed, store):
    feed.stop(remember=False)
    again = referee.RefereeFeed()
    again.resume()
    try:
        assert again.on and again.code == feed.code
    finally:
        again.stop()
    assert json.loads(store.read_text())["on"] is False
    assert not feed.on


def test_two_copies_take_different_ports(feed):
    other = referee.RefereeFeed()
    other.start()
    try:
        assert other.port != feed.port
    finally:
        other.stop()


def test_damaged_file_leaves_it_off(store):
    store.write_text('["on"]')
    f = referee.RefereeFeed()
    f.resume()
    assert not f.on and len(f.code) == 6


def test_live_call_is_sent_before_an_open_replay_is_closed(monkeypatch):
    """The referee shouldn't wait for the operator to close the last one."""
    s = web_session.WebSession()
    try:
        s.referee.start()
        s.phase = "replay"
        result = EventResult(call=EventCall.GOAL, banner="POINT", n_stereo=5, confidence=90.0)
        monkeypatch.setattr(s, "_try_real_decide", lambda *a, **k: result)
        monkeypatch.setattr(s, "_save_event", lambda *a, **k: None)
        monkeypatch.setattr(web_session, "should_open_instant_replay", lambda r: True)
        clip = SimpleNamespace(frames_l=[], frames_r=[], fps=30.0, times_l=[], times_r=[])
        t = threading.Thread(target=s._decide_clip, args=(s._watch_id, clip), daemon=True)
        t.start()
        end = time.time() + 5
        while not s.referee.latest()["calls"] and time.time() < end:
            time.sleep(0.02)
        assert [c["call"] for c in s.referee.latest()["calls"]] == ["goal"]
        assert t.is_alive() and s.phase == "replay"
        s._watch_id += 1
        t.join(3)
    finally:
        s.shutdown()


@pytest.mark.parametrize(("banner", "sent"), [
    ("NO CALL", ("no_call", "No call", None)),
    ("STILL IN PLAY", ("no_cross", "Still in play", 70)),
])
def test_not_sure_is_not_sent_as_still_in_play(banner, sent):
    s = web_session.WebSession()
    try:
        s.referee.start()
        s._tell_referee(EventResult(call=EventCall.NO_CROSS, banner=banner, confidence=70.0))
        call = s.referee.latest()["calls"][0]
        assert (call["call"], call["title"], call["confidence"]) == sent
    finally:
        s.shutdown()


def test_status_follows_the_cameras():
    s = web_session.WebSession()
    try:
        assert s._referee_status() == "paused"
        cams = SimpleNamespace(armed=True, problem="", close=lambda: None)
        s._cams = cams
        assert s._referee_status() == "watching"
        s._checking = True
        assert s._referee_status() == "checking"
        cams.problem = "The left camera was unplugged."
        assert s._referee_status() == "problem"
    finally:
        s._cams = None
        s.shutdown()


def test_switch_link_and_qr(monkeypatch):
    feed = referee.RefereeFeed()
    monkeypatch.setattr(web_api.SESSION, "referee", feed)
    monkeypatch.setattr(referee, "lan_addresses", lambda: ["192.168.43.20"])
    client = TestClient(web_api.app, base_url="http://127.0.0.1:8787")
    assert client.get("/api/referee").json()["on"] is False
    assert client.get("/api/referee/qr").status_code == 404
    try:
        info = client.post("/api/referee", json={"on": True}).json()
        assert info["links"] == [f"http://192.168.43.20:{feed.port}/?code={feed.code}"]
        png = client.get("/api/referee/qr").content
        picture = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        assert cv2.QRCodeDetector().detectAndDecode(picture)[0] == info["links"][0]
        client.post("/api/referee/test")
        assert ask(feed).json()["calls"][0]["call"] == "test"
        assert client.post("/api/referee/code").json()["code"] != info["code"]
        assert client.post("/api/referee", json={"on": False}).json()["on"] is False
    finally:
        feed.stop()
