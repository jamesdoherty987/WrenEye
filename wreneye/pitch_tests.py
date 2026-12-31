"""
Test shots on a made GAA pitch, and runs of them through the ball tracking.

samples/pitch_tests/<shot>/ holds the two goal-camera clips, a view from the
pitch and shot.json with the true flight. A run follows the ball in every clip
the same way as a real shot, makes the call, and compares both with the truth.

    python -m wreneye.pitch_tests                 every shot
    python -m wreneye.pitch_tests fast_low mist   only shots with these in the id
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import re
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from wreneye.fsio import write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "samples" / "pitch_tests"
BUNDLED_RUNS = SHOTS / "results"                    # comes with the app
RUNS = ROOT / "exports" / "stereo" / "pitch_runs"   # made on this computer
BALL_MODEL = ROOT / "models" / "football_yolov8n.pt"
HALF, BEHIND, POST_W, BALL_R = 3.25, 0.05, 0.15, 0.11   # the made goal, in metres
SAFE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


def _read(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# ── Shots ────────────────────────────────────────────────────────────────


def shot_folder(shot_id: str) -> Path | None:
    folder = SHOTS / shot_id
    return folder if SAFE_ID.fullmatch(shot_id) and (folder / "shot.json").is_file() else None


def load_shot(shot_id: str) -> dict | None:
    folder = shot_folder(shot_id)
    return _read(folder / "shot.json") if folder else None


def _sketch(shot: dict) -> dict:
    """The flight and the goal line on the shot's small picture, 0..1 across and down."""
    P, (_, _, w, h) = np.array(shot["view"]["P"]), shot["view"]["pitch"]

    def spot(xyz):
        u, v, d = P @ np.array([*xyz, 1.0])
        return [round(u / d / w, 4), round(v / d / h, 4)] if d > 0.1 else None

    top = shot["post_top"]
    return {
        "trail": [q for p in shot["path"][::3] if (q := spot(p))],
        "plane": [spot(c) for c in ((-HALF, 0, 0), (HALF, 0, 0), (HALF, top, 0), (-HALF, top, 0))],
        "cross": spot(shot["cross"]) if shot["cross"] else None,
    }


def list_shots() -> list[dict]:
    """Every shot with a sketch of its flight, in the order they were planned."""
    found = [s for p in SHOTS.glob("*/shot.json") if (s := _read(p))]
    order = (_read(SHOTS / "order.json") or {}).get("shots", [])
    rank = {name: i for i, name in enumerate(order)}
    found.sort(key=lambda s: (rank.get(s["id"], len(rank)), s["id"]))
    return [{k: v for k, v in s.items() if k not in ("path", "view")} | {"sketch": _sketch(s)} for s in found]


@lru_cache(maxsize=256)
def thumbnail(shot_id: str) -> bytes | None:
    """A small picture of the ball at the goal, from the view on the pitch."""
    shot = load_shot(shot_id)
    if shot is None:
        return None
    cap = cv2.VideoCapture(str(SHOTS / shot_id / "view.mp4"))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(shot["cross_frame"] or shot["frames"] * 0.55))
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        return None
    x, y, w, h = shot["view"]["pitch"]
    small = cv2.resize(frame[y:y + h, x:x + w], (640, 360), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 86])[1].tobytes()


# ── One shot ─────────────────────────────────────────────────────────────


def _frames(path: Path) -> list[np.ndarray]:
    cap, out = cv2.VideoCapture(str(path)), []
    try:
        while (got := cap.read())[0]:
            out.append(cv2.rotate(got[1], cv2.ROTATE_90_COUNTERCLOCKWISE))
    finally:
        cap.release()
    return out


def _r(v, digits: int = 3):
    return None if v is None else [round(float(x), digits) for x in v]


def _box(det):
    return None if det is None else [round(float(x)) for x in det[3][:4]]


def _in_shot(P: np.ndarray, xyz, wh: tuple[int, int], side: int, post_top: float) -> bool:
    """The whole ball is inside this camera's picture, and not behind the post beside it."""
    u, v, w = P @ np.array([*xyz, 1.0])
    if w <= 0:
        return False
    r = 0.9 * BALL_R * float(np.linalg.norm(P[0, :3])) / w
    if not (r < u / w < wh[0] - r and r < v / w < wh[1] - r):
        return False
    lens, post = np.array([side * HALF, -BEHIND]), np.array([side * (HALF + POST_W / 2), 0.0])
    to_ball, to_post = np.array([xyz[0], xyz[2]]) - lens, post - lens
    away = float(np.hypot(*to_ball))
    along = float(to_post @ to_ball) / away
    if not 0 < along < away or xyz[1] * along / away > post_top:
        return True
    return abs(float(to_post[0] * to_ball[1] - to_post[1] * to_ball[0])) / away > POST_W / 2


def check_shot(shot_id: str, model=None) -> dict:
    """Follow the ball in one shot, make the call and compare it with the truth."""
    from wreneye import stereo_plane_calib as plane
    from wreneye.event_pipeline import decide_from_dets, track_clip_quality
    from wreneye.motion_finder import MotionFinder
    from wreneye.settings import apply_settings, get_settings, resolve_goal_rig
    from wreneye.web_session import rig_cameras

    shot = load_shot(shot_id)
    if shot is None:
        raise ValueError(f"No test shot called {shot_id}")
    began = time.perf_counter()
    s = get_settings()
    baseline, behind, _ = resolve_goal_rig(s, gaa_goal=True)
    s = replace(s, gaa_goal=True, baseline_m=baseline, behind_m=behind)
    apply_settings(s)

    frames = [_frames(SHOTS / shot_id / f"{side}.mp4") for side in ("left", "right")]
    n = min(map(len, frames))
    if n < 2:
        raise ValueError(f"The videos of {shot_id} can't be read")
    h, w = frames[0][0].shape[:2]
    data = _read(SHOTS / "plane.json") or {}
    clicks = plane.ClickState()
    clicks.load_dict(data.get("clicks") or {})
    P1, P2, pos_l, pos_r = rig_cameras(data, clicks, s, (w, h))
    fps = float(shot["fps"])
    dets, _ = track_clip_quality(
        *frames, model=model, finder=None if model is not None else MotionFinder(*frames, fps),
        imgsz=s.imgsz, conf=s.yolo_conf, P1=P1, P2=P2, pos_l=pos_l, pos_r=pos_r,
        require_stereo=False, fps=fps,
    )
    got = decide_from_dets(dets, P1, P2, pos_l, pos_r, baseline, align_clicks=clicks, fps=fps, wh=(w, h))

    call = got.call.value if got.call.value in ("goal", "wide", "post") else "no_cross"
    path, truth = [_r(p) for p in got.frame_xyz], shot["path"]
    off = [float(np.linalg.norm(np.subtract(p, t))) for p, t in zip(path, truth) if p]
    could = sum(_in_shot(P1, t, (w, h), -1, shot["post_top"]) and _in_shot(P2, t, (w, h), 1, shot["post_top"]) for t in truth)
    cross = _r(got.crossing_xyz) if call != "no_cross" else None
    miss = None
    if cross and shot["cross"]:
        miss = round(100 * float(np.hypot(cross[0] - shot["cross"][0], cross[1] - shot["cross"][1])), 1)
    return {
        "id": shot_id,
        "call": call,
        "want": shot["call"],
        "right": call == shot["call"],
        "limit": bool(shot["limit"]),
        "confidence": round(float(got.confidence)),
        "cross": cross,
        "cross_frame": int(got.crossing_frame_i) if cross else None,
        "cross_error_cm": miss,
        "track_error_cm": round(100 * float(np.median(off)), 1) if off else None,
        "seen": sum(d.det_l is not None and d.det_r is not None for d in dets),
        "could_see": could,
        "seconds": round(time.perf_counter() - began, 1),
        "path": path,
        "boxes": [[_box(d.det_l), _box(d.det_r)] for d in dets],
        "size": [w, h],
        "P": [[[float(f"{v:.6g}") for v in row] for row in P] for P in (P1, P2)],
        "message": got.message,
    }


# ── Runs ─────────────────────────────────────────────────────────────────

_model = None


def _start_worker(model_path: str | None, threads: int) -> None:
    global _model
    cv2.setNumThreads(threads)
    if model_path:
        from wreneye import stereo_plane_calib as plane

        _model, _ = plane.load_ball_model(model_path)


def _work(shot_id: str) -> dict:
    try:
        return check_shot(shot_id, _model)
    except Exception as exc:  # noqa: BLE001  one bad shot shouldn't end the run
        shot = load_shot(shot_id) or {}
        return {
            "id": shot_id, "call": "failed", "want": shot.get("call"), "right": False,
            "limit": bool(shot.get("limit")), "message": str(exc),
        }


def _summary(result: dict) -> dict:
    return {k: v for k, v in result.items() if k not in ("path", "boxes", "size", "P", "message")}


def run_folder(run_id: str) -> Path | None:
    if not SAFE_ID.fullmatch(run_id):
        return None
    return next((d for d in (RUNS / run_id, BUNDLED_RUNS / run_id) if (d / "run.json").is_file()), None)


def load_result(run_id: str, shot_id: str) -> dict | None:
    folder = run_folder(run_id)
    return _read(folder / f"{shot_id}.json") if folder and SAFE_ID.fullmatch(shot_id) else None


def score(results: list[dict]) -> dict:
    """The run in a few numbers. Known blind spots are counted on their own."""
    fair = [r for r in results if not r["limit"]]
    errors = sorted(r["cross_error_cm"] for r in fair if r.get("cross_error_cm") is not None)
    tracks = [r["track_error_cm"] for r in fair if r.get("track_error_cm") is not None]
    return {
        "right": sum(r["right"] for r in fair),
        "shots": len(fair),
        "blind_spots": len(results) - len(fair),
        "cross_error_cm": round(float(np.median(errors)), 1) if errors else None,
        "worst_cross_error_cm": errors[-1] if errors else None,
        "track_error_cm": round(float(np.median(tracks)), 1) if tracks else None,
    }


def list_runs(most: int = 40) -> list[dict]:
    """Newest first, with each shot's call but not its track."""
    runs = []
    for folder in (RUNS, BUNDLED_RUNS):
        for p in folder.glob("*/run.json"):
            if run := _read(p):
                runs.append(run | {"bundled": folder == BUNDLED_RUNS})
    return sorted(runs, key=lambda r: r["started"], reverse=True)[:most]


class Runner:
    """Runs shots in processes of their own, so the console stays quick."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict = {"running": False}

    def state(self) -> dict:
        with self._lock:
            return dict(self._state)

    def _set(self, **changes) -> None:
        with self._lock:
            self._state = {**self._state, **changes}

    def start(self, shots: list[str] | None = None, *, name: str = "", folder: Path | None = None, workers: int = 0) -> dict:
        known = [s["id"] for s in list_shots()]
        todo = [s for s in known if shots is None or s in shots]
        if not todo:
            raise ValueError("There are no test shots to run")
        now = datetime.now()
        with self._lock:
            if self._state["running"]:
                raise ValueError("A test run is already going")
            base = now.strftime("%Y%m%d-%H%M%S")
            self._stop.clear()
            self._state = {"running": True, "run": base, "done": 0, "total": len(todo), "error": ""}
        run = {
            "id": base, "name": name.strip()[:80], "started": now.isoformat(timespec="seconds"),
            "finder": "model" if BALL_MODEL.is_file() else "movement",
            "all_shots": len(todo) == len(known), "planned": len(todo),
        }
        self._thread = threading.Thread(
            target=self._go, args=(run, todo, (folder or RUNS) / base, workers), name="wreneye-tests", daemon=True,
        )
        self._thread.start()
        return self.state()

    def stop(self) -> None:
        self._stop.set()

    def join(self) -> None:
        if self._thread:
            self._thread.join()

    def _go(self, run: dict, todo: list[str], folder: Path, workers: int) -> None:
        results: list[dict] = []

        def save(finished: bool) -> None:
            order = {s: i for i, s in enumerate(todo)}
            results.sort(key=lambda r: order[r["id"]])
            write_json_atomic(folder / "run.json", {
                **run, "finished": finished, "score": score(results), "results": [_summary(r) for r in results],
            })

        try:
            folder.mkdir(parents=True, exist_ok=True)
            save(False)
            model = str(BALL_MODEL) if run["finder"] == "model" else None
            cores = os.cpu_count() or 2
            # One process when the model runs: more would fight over the graphics card
            count = workers or (1 if model else max(1, min(6, cores // 2)))
            pool = ProcessPoolExecutor(
                count, mp_context=multiprocessing.get_context("spawn"),
                initializer=_start_worker, initargs=(model, max(1, cores // count)),
            )
            try:
                left = {pool.submit(_work, s) for s in todo}
                while left and not self._stop.is_set():
                    ready, left = wait(left, timeout=0.5, return_when=FIRST_COMPLETED)
                    for job in ready:
                        result = job.result()
                        (folder / f"{result['id']}.json").write_text(
                            json.dumps(result, separators=(",", ":")), encoding="utf-8",
                        )
                        results.append(result)
                    if ready:
                        save(False)
                        self._set(done=len(results))
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
            save(len(results) == len(todo))
        except Exception as exc:  # noqa: BLE001
            self._set(error=str(exc))
        finally:
            self._set(running=False)


RUNNER = Runner()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shots", nargs="*", help="ids, or parts of ids (default: every shot)")
    ap.add_argument("--name", default="", help="a name to know the run by")
    ap.add_argument("--workers", type=int, default=0, help="shots at a time")
    ap.add_argument("--bundle", action="store_true", help="keep the run with the samples, not in exports/")
    args = ap.parse_args()
    picked = [s["id"] for s in list_shots() if not args.shots or any(a in s["id"] for a in args.shots)]
    if not picked:
        ap.error("no shot matches")
    folder = BUNDLED_RUNS if args.bundle else RUNS
    began = time.time()
    run_id = RUNNER.start(picked, name=args.name, folder=folder, workers=args.workers)["run"]
    RUNNER.join()
    if error := RUNNER.state()["error"]:
        print(f"The run failed: {error}", file=sys.stderr)
        return 1
    run = _read(folder / run_id / "run.json") or {}
    for r in run["results"]:
        mark = "blind" if r["limit"] else " ok  " if r["right"] else "WRONG"
        print(f"{mark} {r['id']:<26} want {r['want']:<9} got {r['call']:<9} cross off {r.get('cross_error_cm')} cm  "
              f"track {r.get('track_error_cm')} cm  seen {r.get('seen')}/{r.get('could_see')}  {r.get('seconds')}s")
    print(f"{run['score']}  {time.time() - began:.0f} s  {folder / run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
