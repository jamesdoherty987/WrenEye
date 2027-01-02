"""FastAPI + WebSocket bridge for the Scorejury React UI."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import subprocess
import threading
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from scorejury import clip_catalog, labels_store, pitch_tests, train_annot
from scorejury.charuco_board import (
    board_is_current,
    BoardConfig,
    detect_board,
    save_board_png,
    solve_intrinsics_charuco,
)
from scorejury.compute import (
    configure_runtime,
    describe_compute,
    warn_cpu_torch_with_nvidia,
)
from scorejury.demo_clip import lens_practice, list_demos
from scorejury.event_pipeline import EVENTS_DIR, SAVED_DIR
from scorejury.fsio import is_inside
from scorejury.lens_calib import MIN_CAPTURES, load_saved_lenses
from scorejury.lens_capture import side_name
from scorejury.referee import qr_png
from scorejury.settings import (
    CONFIG_UI_KEYS,
    get_settings,
    save_config_from_ui,
    validate_config_updates,
)
from scorejury.web_errors import BOARD_NOT_FOUND, AppError, wrap_exception
from scorejury.web_log import LOG
from scorejury.web_session import SESSION, EXPORTS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_DIST = PROJECT_ROOT / "web" / "dist"

COMPUTE = configure_runtime()  # GPU + CPU thread setup, before any model loads
warn_cpu_torch_with_nvidia()
LOG.info(f"Running on {describe_compute(COMPUTE)}")

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    SESSION.referee.resume()
    yield
    SESSION.referee.stop(remember=False)


app = FastAPI(title="Scorejury", version="1.0", lifespan=_lifespan)


LOOPBACK = {"localhost", "127.0.0.1", "::1"}
# Set by scorejury.web when it only listens on this computer
LOCAL_ONLY_ENV = "SCOREJURY_LOCAL_ONLY"


def origin_allowed(origin: str | None, host: str | None) -> bool:
    """
    Only this app's own page may use the API. Any website open in the same
    browser can reach 127.0.0.1, and would otherwise see the cameras and press
    buttons. The dev server runs on another port of this computer, so that's fine.
    """
    try:
        served = urlsplit(f"//{host or ''}").hostname
        page = urlsplit(origin or "")
    except ValueError:
        return False
    if os.environ.get(LOCAL_ONLY_ENV) == "1" and served not in LOOPBACK:
        return False  # a website's own name, pointed at this computer
    if not origin:
        return True  # not a page's script: curl, a typed address
    if page.scheme not in ("http", "https") or not page.hostname:
        return False
    if page.hostname in LOOPBACK:
        return served in LOOPBACK
    return page.netloc == host


@app.middleware("http")
async def _own_page_only(request, call_next):
    if not origin_allowed(request.headers.get("origin"), request.headers.get("host")):
        return JSONResponse(
            status_code=403,
            content={
                "code": "FOREIGN_ORIGIN",
                "title": "Blocked",
                "detail": "Only the Scorejury page can use this.",
                "hint": "",
                "log_id": "",
            },
        )
    return await call_next(request)


# —— helpers ——
def _ok(data: Any = None, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"ok": True}
    if data is not None:
        out["data"] = data
    out.update(extra)
    return out


def _safe_under(root: Path, rel: str) -> Path:
    target = (root / rel).resolve()
    if target == root.resolve() or not is_inside(root, target):
        raise HTTPException(status_code=400, detail="Invalid path")
    return target


@app.exception_handler(AppError)
async def _app_error_handler(_req, exc: AppError):
    LOG.error(exc.title, code=exc.code, detail=exc.detail, hint=exc.hint)
    return JSONResponse(status_code=exc.status, content=exc.to_dict())


@app.exception_handler(Exception)
async def _generic_handler(_req, exc: Exception):
    err, tb = wrap_exception(exc)
    LOG.error(err.title, code=err.code, detail=err.detail or tb, hint=err.hint)
    if tb:
        LOG.error(tb[:2000], code="TRACE")
    return JSONResponse(status_code=err.status, content=err.to_dict())


# —— health / state ——
@app.get("/api/health")
def health():
    return {"ok": True, "service": "scorejury-web"}


@app.get("/api/state")
def get_state():
    return SESSION.snapshot()


@app.get("/api/logs")
def get_logs(level: str = "all", limit: int = 200):
    return {"logs": LOG.list(level=level, limit=limit)}


@app.post("/api/logs/clear")
def clear_logs():
    LOG.clear()
    return _ok()


# —— demos / source ——
@app.get("/api/demos")
def demos():
    items = []
    for d in list_demos():
        items.append({
            "name": d.name,
            "label": d.label(),
            "call": d.call,
            "path": str(d.path),
        })
    return {"demos": items}


# —— test shots ——
def _found(data):
    if data is None:
        raise HTTPException(404, "Not found")
    return data


@app.get("/api/tests")
def tests():
    return {"shots": pitch_tests.list_shots(), "runs": pitch_tests.list_runs(), "runner": pitch_tests.RUNNER.state()}


@app.get("/api/tests/shots/{shot_id}")
def test_shot(shot_id: str):
    return _found(pitch_tests.load_shot(shot_id))


@app.get("/api/tests/shots/{shot_id}/video")
def test_video(shot_id: str):
    folder = _found(pitch_tests.shot_folder(shot_id))
    return FileResponse(folder / "view.mp4", media_type="video/mp4")


@app.get("/api/tests/shots/{shot_id}/thumb")
def test_thumb(shot_id: str):
    return Response(_found(pitch_tests.thumbnail(shot_id)), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/tests/runs/{run_id}/{shot_id}")
def test_result(run_id: str, shot_id: str):
    return _found(pitch_tests.load_result(run_id, shot_id))


class TestRunBody(BaseModel):
    shots: list[str] | None = None
    name: str = ""


@app.post("/api/tests/run")
def start_tests(body: TestRunBody):
    try:
        state = pitch_tests.RUNNER.start(body.shots, name=body.name)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    LOG.action(f"Running {state['total']} test shots")
    return _ok(state)


@app.post("/api/tests/stop")
def stop_tests():
    pitch_tests.RUNNER.stop()
    return _ok()


class SourceBody(BaseModel):
    mode: str
    demo: str | None = None
    left: int | str | None = None
    right: int | str | None = None


@app.post("/api/source")
def set_source(body: SourceBody):
    cameras = None if body.left is None and body.right is None else (body.left, body.right)
    state = SESSION.set_source(body.mode, body.demo, cameras)
    return _ok(state)


@app.get("/api/cameras")
def cameras():
    return {"cameras": SESSION.list_cameras()}


class ActionBody(BaseModel):
    name: str
    payload: dict[str, Any] = Field(default_factory=dict)


@app.post("/api/action")
def do_action(body: ActionBody):
    LOG.action(f"Action {body.name}")
    result = SESSION.action(body.name, body.payload)
    return _ok(result)


# —— frames (HTTP poll fallback) ——
@app.get("/api/frame/{side}")
def frame_side(side: str):
    jl, jr = SESSION.get_jpegs()
    data = jl if side.lower().startswith("l") else jr
    if not data:
        return Response(status_code=204)
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/replay/ortho")
def replay_ortho():
    """Goal + per-frame ball for the plan / elevation / end views."""
    return {"scene": SESSION.ortho_scene()}


# —— settings ——
@app.get("/api/settings")
def settings_get():
    s = get_settings(reload=True)
    flat = {key: getattr(s, key) for _, key in CONFIG_UI_KEYS}
    # Shown for reference on the Settings page
    flat.update({
        "motion_diff_threshold": s.motion_diff_threshold,
        "motion_min_blob_area": s.motion_min_blob_area,
        "plane_cross_m": s.plane_cross_m,
        "post_margin_m": s.post_margin_m,
        "yolo_conf": s.yolo_conf,
        "pre_roll_s": s.pre_roll_s,
        "lost_s": s.lost_s,
    })
    return {
        "settings": flat,
        "editable": [k for _, k in CONFIG_UI_KEYS],
        "session_active": SESSION.source_ready and SESSION.phase not in ("idle",),
    }


class SettingsBody(BaseModel):
    updates: dict[str, Any]


@app.put("/api/settings")
def settings_put(body: SettingsBody):
    # Only CONFIG_UI_KEYS go through save_config_from_ui
    allowed = {k for _, k in CONFIG_UI_KEYS}
    filtered = {k: v for k, v in body.updates.items() if k in allowed}
    if not filtered:
        raise ValueError("No editable fields in update")
    # Validate first for clear field errors
    keyed = {}
    for sec, key in CONFIG_UI_KEYS:
        if key in filtered:
            keyed[(sec, key)] = filtered[key]
    validate_config_updates(keyed)
    s = save_config_from_ui(filtered)
    active = SESSION.source_ready and SESSION.phase not in ("idle",)
    msg = "Saved scorejury.toml"
    if active:
        msg += " — takes effect on next Arm / Align"
        LOG.warn(msg)
    else:
        LOG.action(msg)
    flat = {key: getattr(s, key) for _, key in CONFIG_UI_KEYS}
    return _ok({"settings": flat, "message": msg, "deferred": active})


# —— the referee's watch ——
class RefereeBody(BaseModel):
    on: bool


@app.get("/api/referee")
def referee():
    return SESSION.referee.info()


@app.post("/api/referee")
def referee_switch(body: RefereeBody):
    if body.on:
        SESSION.referee.start()
    else:
        SESSION.referee.stop()
    return SESSION.referee.info()


@app.post("/api/referee/code")
def referee_code():
    SESSION.referee.new_code()
    return SESSION.referee.info()


@app.post("/api/referee/test")
def referee_test():
    """Shows "Test" on every connected watch, so it can be checked before a match."""
    SESSION.referee.publish("test", practice=True)
    return SESSION.referee.info()


@app.get("/api/referee/qr")
def referee_qr():
    links = SESSION.referee.links() if SESSION.referee.on else []
    if not links:
        raise HTTPException(404, "Not on a network")
    return Response(qr_png(links[0]), media_type="image/png", headers={"Cache-Control": "no-store"})


# —— events / saved / labels ——
_convert_locks: dict[Path, threading.Lock] = {}
_convert_guard = threading.Lock()


def ensure_browser_mp4(src: Path) -> Path:
    """See _browser_mp4. The player asks for one video several times at once."""
    with _convert_guard:
        lock = _convert_locks.setdefault(src, threading.Lock())
    with lock:
        return _browser_mp4(src)


def _browser_mp4(src: Path) -> Path:
    """
    Return an H.264/yuv420p MP4 browsers can decode.

    OpenCV writes mp4v (MPEG-4 Part 2) which Chrome/Edge often show as a grey
    box. Prefer a cached *_web.mp4 built with ffmpeg when available.
    """
    if not src.is_file():
        raise FileNotFoundError(src)
    if src.suffix.lower() != ".mp4":
        return src
    web = src.with_name(f"{src.stem}_web.mp4")
    try:
        if web.is_file() and web.stat().st_mtime >= src.stat().st_mtime and web.stat().st_size > 0:
            return web
    except OSError:
        pass
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        LOG.warn(
            f"ffmpeg missing — serving {src.name} as-is (may not play in browser)",
            hint="Install ffmpeg for Label playback",
        )
        return src
    tmp = web.with_name(f"{web.stem}.tmp{web.suffix}")
    try:
        if tmp.is_file():
            tmp.unlink()
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-movflags",
            "+faststart",
            "-an",
            str(tmp),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        tmp.replace(web)
        LOG.info(f"Browser MP4 ready · {web.name}")
        return web
    except Exception as exc:  # noqa: BLE001
        LOG.warn(f"H.264 convert failed for {src.name}: {exc}")
        try:
            if tmp.is_file():
                tmp.unlink()
        except OSError:
            pass
        return src


def _folder_key(lab: dict[str, Any] | None, meta: dict[str, Any] | None = None) -> str:
    """Virtual folder: unlabeled | goal | wide | post | no_cross | no_ball | other | discard."""
    # The label file is what every relabel writes, so it wins over the clip's own copy
    if lab and lab.get("label") == "discard":
        return "discard"
    key = clip_catalog.normalize_outcome(str((lab or {}).get("label") or ""))
    if not key and meta:
        key = clip_catalog.normalize_outcome(
            str(meta.get("outcome") or meta.get("truth_label") or "")
        )
    return key or "unlabeled"


def _list_events() -> list[dict[str, Any]]:
    out = []
    if not EVENTS_DIR.is_dir():
        return out
    for p in sorted(EVENTS_DIR.glob("event_*.json"), reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        eid = p.stem
        lab = labels_store.get_label(eid)
        mp4 = p.with_suffix(".mp4")
        title = (lab or {}).get("title") or data.get("title") or ""
        out.append({
            "id": eid,
            "kind": "event",
            "title": title,
            "call": data.get("call") or data.get("banner", ""),
            "banner": data.get("banner", ""),
            "note": (lab or {}).get("note") or data.get("message", ""),
            "n_frames": data.get("n_frames"),
            "message": data.get("message", ""),
            "video": mp4.name if mp4.is_file() else data.get("video"),
            "has_video": mp4.is_file(),
            "label": lab,
            "call_correct": (lab or {}).get("call_correct"),
            "folder": _folder_key(lab),
            "mtime": p.stat().st_mtime,
        })
    return out


def _list_saved() -> list[dict[str, Any]]:
    out = []
    if not SAVED_DIR.is_dir():
        return out
    for folder in sorted(SAVED_DIR.iterdir(), reverse=True):
        if not folder.is_dir():
            continue
        # Skip junk; require meta or a video
        meta: dict[str, Any] = {}
        mp = folder / "meta.json"
        if mp.is_file():
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                meta = {}
        has_video = (folder / "side_by_side.mp4").is_file()
        if not meta and not has_video:
            continue
        lab = labels_store.get_label(folder.name)
        cats = clip_catalog.classify_from_meta(meta, lab)
        folder_key = _folder_key(lab, meta)
        title = (
            meta.get("title")
            or (lab or {}).get("title")
            or meta.get("operator_note")
            or ""
        )
        out.append({
            "id": folder.name,
            "kind": "saved",
            "title": title,
            "call": meta.get("call", ""),
            "banner": meta.get("banner", ""),
            "note": meta.get("operator_note", "") or (lab or {}).get("note") or "",
            "n_frames": meta.get("n_frames"),
            "has_video": has_video,
            "has_still": (folder / "still.png").is_file(),
            "label": lab,
            "call_correct": (
                (lab or {}).get("call_correct")
                if lab and "call_correct" in (lab or {})
                else meta.get("call_correct")
            ),
            "place": cats["place"],
            "outcome": folder_key,
            "verdict": cats["verdict"],
            "folder": folder_key,
            "path": str(folder),
            "mtime": folder.stat().st_mtime,
        })
    return out


@app.get("/api/events")
def events_list():
    return {"events": _list_events(), "progress": labels_store.progress()}


@app.get("/api/saved")
def saved_list():
    return {"saved": _list_saved(), "progress": labels_store.progress()}


@app.get("/api/events/{item_id}/media")
def event_media(item_id: str):
    path = _safe_under(EVENTS_DIR, f"{item_id}.mp4")
    if not path.is_file():
        raise HTTPException(404, "Video not found")
    playable = ensure_browser_mp4(path)
    return FileResponse(playable, media_type="video/mp4", filename=playable.name)


@app.get("/api/saved/{item_id}/media")
def saved_media(item_id: str, which: str = "side_by_side"):
    folder = _safe_under(SAVED_DIR, item_id)
    name = {
        "side_by_side": "side_by_side.mp4",
        "left": "left.mp4",
        "right": "right.mp4",
        "still": "still.png",
    }.get(which, "side_by_side.mp4")
    path = folder / name
    if not path.is_file():
        raise HTTPException(404, "Media not found")
    if path.suffix.lower() == ".png":
        return FileResponse(path, media_type="image/png", filename=path.name)
    playable = ensure_browser_mp4(path)
    return FileResponse(playable, media_type="video/mp4", filename=playable.name)


class LabelBody(BaseModel):
    label: str
    note: str = ""
    source: str = "event"
    auto_call: str = ""
    call_correct: bool | None = None
    title: str = ""


@app.put("/api/events/{item_id}/label")
@app.put("/api/saved/{item_id}/label")
def put_label(item_id: str, body: LabelBody):
    folder = _safe_under(SAVED_DIR, item_id)
    correct = {"call_correct": body.call_correct} if "call_correct" in body.model_fields_set else {}
    entry = labels_store.set_label(
        item_id,
        body.label,
        note=body.note,
        source=body.source,
        auto_call=body.auto_call,
        title=body.title,
        **correct,
    )
    # A kept clip carries its own copy, which Train and the clip list read
    if (folder / "meta.json").is_file():
        clip_catalog.write_meta_fields(
            folder,
            truth_label=entry["label"],
            outcome=clip_catalog.normalize_outcome(entry["label"]) or None,
            call_correct=entry["call_correct"],
            verdict=clip_catalog.normalize_verdict(entry["call_correct"]),
            operator_note=body.note.strip(),
            **({"title": body.title.strip()} if body.title.strip() else {}),
        )
    LOG.action(f"Labeled {item_id} → {entry['label']}")
    return _ok(entry)


class SavedNoteBody(BaseModel):
    note: str | None = None
    title: str | None = None
    call_correct: bool | None = None
    place: str | None = None
    outcome: str | None = None
    verdict: str | None = None


@app.patch("/api/saved/{item_id}")
def patch_saved(item_id: str, body: SavedNoteBody):
    folder = _safe_under(SAVED_DIR, item_id)
    mp = folder / "meta.json"
    if not mp.is_file():
        raise HTTPException(404, "Saved run not found")
    fields: dict[str, Any] = {}
    if body.note is not None:
        fields["note"] = body.note
    if body.title is not None:
        fields["title"] = body.title
    if body.place is not None:
        fields["place"] = body.place
    if body.outcome is not None:
        fields["outcome"] = body.outcome
    if body.verdict is not None:
        fields["verdict"] = body.verdict
    elif body.call_correct is not None or "call_correct" in body.model_fields_set:
        fields["verdict"] = clip_catalog.normalize_verdict(body.call_correct)
    data = clip_catalog.apply_categories(folder, **fields)
    # Keep labels store in sync when outcome set
    if body.outcome:
        try:
            labels_store.set_label(
                item_id,
                body.outcome,
                note=body.note or str(data.get("operator_note") or ""),
                source="saved",
                auto_call=str(data.get("call") or ""),
                call_correct=data.get("call_correct"),
                title=body.title if body.title is not None else str(data.get("title") or ""),
            )
        except ValueError:
            pass
    return _ok(data)


@app.get("/api/categories")
def get_categories():
    return clip_catalog.catalog_public()


class PlaceBody(BaseModel):
    name: str


@app.post("/api/categories/places")
def post_place(body: PlaceBody):
    try:
        slug = clip_catalog.add_place(body.name)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _ok({"place": slug, **clip_catalog.catalog_public()})


class SyncBody(BaseModel):
    ids: list[str] | None = None


@app.post("/api/labels/sync-manifest")
def sync_manifest(body: SyncBody):
    result = labels_store.sync_to_manifest(body.ids)
    LOG.action(f"Synced {result['synced']} labels → manifest")
    return _ok(result)


@app.get("/api/labels")
def labels_all():
    return {"labels": labels_store.all_labels(), "progress": labels_store.progress()}


# —— train / frame annotation (ball boxes + negatives) ——
@app.get("/api/train/videos")
def train_videos():
    return {"videos": train_annot.list_videos(), "stats": train_annot.dataset_stats()}


def _train_vid(video_id: str) -> str:
    return train_annot.decode_video_id(video_id)


@app.get("/api/train/videos/{video_id}/meta")
def train_video_meta(video_id: str):
    try:
        return train_annot.video_detail(_train_vid(video_id))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/train/videos/{video_id}/frame/{frame_i}")
def train_frame_image(video_id: str, frame_i: int):
    vid = _train_vid(video_id)
    try:
        frame, info = train_annot.read_frame(vid, frame_i)
        jpeg = train_annot.encode_jpeg(frame)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except IndexError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, str(exc)) from exc
    headers = {
        "X-Frame-Status": info.get("status") or "todo",
        "X-Frame-Index": str(info.get("frame_i", frame_i)),
        # Labels never change the picture, so going back and forth is free
        "Cache-Control": "private, max-age=3600",
    }
    return Response(content=jpeg, media_type="image/jpeg", headers=headers)


@app.get("/api/train/videos/{video_id}/strip")
def train_strip(video_id: str, start: int = 0, count: int = 120):
    try:
        return {"frames": train_annot.strip_status(_train_vid(video_id), start, count)}
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/train/videos/{video_id}/overview")
def train_overview(video_id: str, buckets: int = 180):
    try:
        return train_annot.overview(_train_vid(video_id), buckets=buckets)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/train/videos/{video_id}/labels")
def train_labels_map(video_id: str):
    try:
        return train_annot.labels_map(_train_vid(video_id))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


class TrainLabelBody(BaseModel):
    action: str
    box: dict[str, float] | None = None


@app.post("/api/train/videos/{video_id}/frame/{frame_i}/label")
def train_label_frame(video_id: str, frame_i: int, body: TrainLabelBody):
    vid = _train_vid(video_id)
    try:
        result = train_annot.label_frame(vid, frame_i, body.action, body.box)
        nxt = train_annot.next_todo(vid, after=frame_i)
        LOG.action(f"Train label {vid} f{frame_i} → {result.get('status')}")
        return _ok({**result, "next_todo": nxt})
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, str(exc)) from exc


@app.get("/api/train/videos/{video_id}/next-todo")
def train_next_todo(video_id: str, after: int = -1):
    try:
        return {"frame_i": train_annot.next_todo(_train_vid(video_id), after=after)}
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/train/videos/{video_id}/skip-static")
def train_skip_static(video_id: str):
    """Mark unlabeled static frames as skip (motion filter)."""
    vid = _train_vid(video_id)
    try:
        result = train_annot.skip_static_frames(vid)
        LOG.action(
            f"Train skip-static {vid}: skipped {result.get('skipped')} "
            f"kept {result.get('kept_todo')}"
        )
        return _ok(result)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, str(exc)) from exc


@app.get("/api/train/status")
def train_job_status():
    return train_annot.train_status()


@app.post("/api/train/start")
def train_job_start():
    try:
        return _ok(train_annot.start_train())
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc


# —— calibration / board ——
@app.get("/api/calib/board")
def board_info():
    cfg = BoardConfig()
    png = EXPORTS / "charuco" / "charuco_board.png"
    return {
        "config": cfg.to_dict(),
        "exists": board_is_current(png),
        "path": str(png) if board_is_current(png) else None,
        "min_captures": MIN_CAPTURES,
    }


@app.post("/api/calib/board/generate")
def board_generate():
    path = save_board_png()
    LOG.action(f"Generated ChArUco board → {path}")
    return _ok({"path": str(path), "url": "/api/calib/board/image"})


@app.get("/api/calib/board/image")
def board_image():
    png = EXPORTS / "charuco" / "charuco_board.png"
    if not board_is_current(png):
        save_board_png(png)
    return FileResponse(png, media_type="image/png")


@app.post("/api/calib/board/detect")
def board_detect_once(side: str = "left"):
    frame = SESSION.capture_for_lens(side)
    det = detect_board(frame, draw=True)
    if not det.found:
        raise BOARD_NOT_FOUND
    overlay_b64 = None
    if det.overlay_bgr is not None:
        import cv2
        ok, buf = cv2.imencode(".jpg", det.overlay_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            overlay_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return _ok({**det.to_dict(), "overlay_jpeg_b64": overlay_b64})


@app.post("/api/calib/lens/capture")
def lens_capture(side: str = "left"):
    side = side_name(side)
    n = SESSION.lens_pictures.add(side, SESSION.capture_for_lens(side))
    if n is None:
        raise BOARD_NOT_FOUND
    LOG.action(f"Lens capture {side}: {n}/{MIN_CAPTURES}")
    return _ok({"side": side, "count": n, "need": MIN_CAPTURES, "ready": n >= MIN_CAPTURES})


@app.post("/api/calib/lens/auto")
def lens_auto(on: bool = True):
    """Take the pictures without anyone at the computer, whenever the board is still."""
    if on and not SESSION.source_ready:
        raise ValueError("Turn on the cameras first")
    SESSION.lens_pictures.auto = on
    LOG.action("Taking lens pictures by itself" if on else "Stopped taking lens pictures")
    return _ok(lens_status())


@app.post("/api/calib/practice")
def lens_practice_mode(on: bool = True):
    """Open or close the clips of a made board, for trying out lens calibration."""
    if on and lens_practice() is None:
        raise HTTPException(404, "The practice clips aren't installed")
    SESSION.practise_lens(on)
    return _ok(lens_status())


@app.get("/api/calib/lens/status")
def lens_status():
    saved = load_saved_lenses()
    return {
        **SESSION.lens_pictures.status(),
        "summary": saved.summary(),
        "path": str(saved.path) if saved.path else None,
        "practice": SESSION.practising_lens,
        "can_practise": lens_practice() is not None,
    }


@app.post("/api/calib/lens/reset")
def lens_reset(side: str | None = None):
    SESSION.lens_pictures.clear(side)
    return _ok(lens_status())


@app.post("/api/calib/lens/solve")
def lens_solve(side: str = "left"):
    side = side_name(side)
    frames = SESSION.lens_pictures.frames(side)
    if len(frames) < MIN_CAPTURES:
        raise ValueError(f"Need ≥{MIN_CAPTURES} captures for {side}, have {len(frames)}")
    try:
        intr = solve_intrinsics_charuco(frames, side=side)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc
    used = SESSION.use_measured_lens(intr)
    LOG.action(f"Lens calib {side} RMS={intr.rms:.3f}px" + (" (practice, not saved)" if used["practice"] else ""))
    return _ok({
        "side": side, "rms": intr.rms, "focal": float(intr.camera_matrix[0, 0]),
        "width": intr.image_width, "height": intr.image_height, **used,
    })


# —— WebSocket ——
def pack_frames(left: bytes, right: bytes) -> bytes:
    """Both JPEGs in one binary message: length of the left one (4 bytes), left, right."""
    return len(left).to_bytes(4, "big") + left + right


class _Outbox:
    """
    What one browser still has to be sent. State and pictures are only worth
    having fresh, so a slow browser skips to the newest instead of falling behind.
    """

    def __init__(self) -> None:
        self._ready = asyncio.Event()
        self._state: dict | None = None
        self._frames = False
        self._logs: deque[dict] = deque(maxlen=200)
        self.wants_frames = False

    def put(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "state":
            self._state = msg
        elif kind == "frames":
            if not self.wants_frames:
                return
            self._frames = True
        else:
            self._logs.append(msg)
        self._ready.set()

    async def send_next(self, ws: WebSocket) -> None:
        await self._ready.wait()
        self._ready.clear()
        while self._logs:
            await ws.send_json(self._logs.popleft())
        if self._state is not None:
            state, self._state = self._state, None
            await ws.send_json(state)
        if self._frames:
            self._frames = False
            await ws.send_bytes(pack_frames(*SESSION.get_jpegs()))


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    """
    Out: {"type": "state" | "log" | "logs" | "error"} and, while the page shows
    pictures, binary frames (see pack_frames). In: {"type": "frames", "on": bool}
    and {"type": "action", "name", "payload"}.
    """
    if not origin_allowed(ws.headers.get("origin"), ws.headers.get("host")):
        await ws.close(code=1008)
        return
    await ws.accept()
    out = _Outbox()
    loop = asyncio.get_running_loop()

    def _push(msg: dict) -> None:
        try:
            loop.call_soon_threadsafe(out.put, msg)
        except RuntimeError:  # the server is shutting down
            pass

    def _watch(on: bool) -> None:
        if on != out.wants_frames:
            out.wants_frames = on
            SESSION.add_viewer(1 if on else -1)
            if on:  # a paused replay sends nothing new by itself
                out.put({"type": "frames"})

    unsub_session = SESSION.subscribe(_push)
    unsub_log = LOG.subscribe(lambda e: _push({"type": "log", **e.to_dict()}))
    out.put({"type": "state", "state": SESSION.snapshot()})
    out.put({"type": "logs", "logs": LOG.list(limit=50)})

    async def sender() -> None:
        while True:
            await out.send_next(ws)

    send_task = asyncio.create_task(sender())
    try:
        while True:
            try:
                data = json.loads(await ws.receive_text())
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue
            typ = data.get("type")
            if typ == "ping":
                out.put({"type": "pong"})
            elif typ == "frames":
                _watch(bool(data.get("on")))
            elif typ == "action":
                try:
                    # Off the event loop: opening a source or saving takes seconds
                    await asyncio.to_thread(
                        SESSION.action, data.get("name", ""), data.get("payload") or {},
                    )
                except Exception as exc:  # noqa: BLE001
                    err, _tb = wrap_exception(exc)
                    out.put({"type": "error", **err.to_dict()})
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        send_task.cancel()
        _watch(False)
        unsub_session()
        unsub_log()


# —— static UI ——
if WEB_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_DIST), html=True), name="ui")
