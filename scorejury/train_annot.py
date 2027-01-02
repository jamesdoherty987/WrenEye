"""Frame-level football annotation for YOLO training (web Train tab)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from scorejury.fsio import is_inside, set_aside_broken, write_json_atomic

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "dataset" / "football"
VIDEOS_DIR = DATA_ROOT / "videos"
ANNOT_DIR = DATA_ROOT / "annotate"
RAW_DIR = DATA_ROOT / "raw"
NEG_DIR = DATA_ROOT / "negatives"
YOLO_IMG = DATA_ROOT / "yolo" / "train" / "images"
YOLO_LBL = DATA_ROOT / "yolo" / "train" / "labels"
DATA_YAML = DATA_ROOT / "yolo" / "data.yaml"
TRAIN_SCRIPT = PROJECT_ROOT / "training" / "train_football.py"
MODELS_DIR = PROJECT_ROOT / "models"
SAVED_DIR = PROJECT_ROOT / "exports" / "stereo" / "saved"
SAMPLES_DIR = PROJECT_ROOT / "samples"

CLASS_ID = 0
JPEG_QUALITY = 92

MAX_OPEN_VIDEOS = 3  # an open video holds memory and, on Windows, locks its file

_lock = threading.Lock()  # guards _caps and every read from them
_annot_lock = threading.RLock()  # held from reading an annotation file to saving it
_caps: OrderedDict[str, cv2.VideoCapture] = OrderedDict()
_meta_cache: dict[str, dict[str, Any]] = {}
_train_lock = threading.Lock()
_train_proc: subprocess.Popen | None = None
_train_log: list[str] = []
_train_started = 0.0
_train_finished: dict[str, Any] | None = None


def _ensure_dirs() -> None:
    for p in (VIDEOS_DIR, ANNOT_DIR, RAW_DIR, NEG_DIR, YOLO_IMG, YOLO_LBL):
        p.mkdir(parents=True, exist_ok=True)


def decode_video_id(raw: str) -> str:
    """URL-safe ids use ``---`` instead of ``/`` (saved/demo clips)."""
    return (raw or "").replace("---", "/").replace("\\", "/")


def encode_video_id(video_id: str) -> str:
    return (video_id or "").replace("/", "---")


def _annot_path(video_id: str) -> Path:
    safe = video_id.replace("\\", "/").replace("/", "__")
    return ANNOT_DIR / f"{safe}.json"


def _video_path(video_id: str) -> Path:
    """
    Resolve a video id to a file.

    Ids:
      - ``football_000003.mp4`` → dataset/football/videos/
      - ``saved/<folder>/left.mp4`` (or right / side_by_side)
      - ``demo/<relpath>`` under samples/ (forward slashes)
    """
    raw = (video_id or "").replace("\\", "/").strip()
    if not raw or ".." in raw or raw.startswith("/"):
        raise ValueError("Invalid video id")

    if raw.startswith("saved/"):
        parts = raw.split("/")
        if len(parts) != 3 or parts[2] not in ("left.mp4", "right.mp4", "side_by_side.mp4"):
            raise ValueError("Invalid saved clip id")
        folder = parts[1]
        path = (SAVED_DIR / folder / parts[2]).resolve()
        if not is_inside(SAVED_DIR, path):
            raise ValueError("Invalid saved path")
    elif raw.startswith("demo/"):
        rel = raw[len("demo/") :]
        path = (SAMPLES_DIR / rel).resolve()
        if not is_inside(SAMPLES_DIR, path):
            raise ValueError("Invalid demo path")
    else:
        name = Path(raw).name
        if name != raw:
            raise ValueError("Invalid video id")
        path = (VIDEOS_DIR / name).resolve()
        if not is_inside(VIDEOS_DIR, path):
            raise ValueError("Invalid video path")

    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {raw}")
    return path


def _display_name(video_id: str, path: Path) -> str:
    if video_id.startswith("saved/"):
        folder = video_id.split("/")[1]
        side = path.stem
        return f"Saved · {folder}" + ("" if side == "left" else f" ({side})")
    if video_id.startswith("demo/"):
        return f"Demo · {path.stem}"
    return path.name


def _source_kind(video_id: str) -> str:
    if video_id.startswith("saved/"):
        return "saved"
    if video_id.startswith("demo/"):
        return "demo"
    return "folder"


def _load_annot(video_id: str) -> dict[str, Any]:
    path = _annot_path(video_id)
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("frames", {})
                return data
        except ValueError:
            # Saving over a damaged file would wipe every label in it
            set_aside_broken(path)
    return {"video": video_id, "frames": {}}


def _save_annot(video_id: str, data: dict[str, Any]) -> None:
    write_json_atomic(_annot_path(video_id), data)


def _open_cap_locked(video_id: str) -> cv2.VideoCapture:
    """The open video for this clip; the least recently used ones get closed."""
    cap = _caps.get(video_id)
    if cap is not None and cap.isOpened():
        _caps.move_to_end(video_id)
        return cap
    path = _video_path(video_id)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path.name}")
    _caps[video_id] = cap
    while len(_caps) > MAX_OPEN_VIDEOS:
        _caps.popitem(last=False)[1].release()
    return cap


def _video_meta(video_id: str) -> dict[str, Any]:
    if video_id in _meta_cache:
        return _meta_cache[video_id]
    path = _video_path(video_id)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {path.name}")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    if fps <= 1:
        fps = 30.0
    meta = {
        "id": video_id,
        "name": _display_name(video_id, path),
        "file": path.name,
        "source": _source_kind(video_id),
        "n_frames": max(0, n),
        "fps": round(fps, 2),
        "width": w,
        "height": h,
    }
    _meta_cache[video_id] = meta
    return meta


def _frame_counts(annot: dict[str, Any]) -> dict[str, int]:
    frames = annot.get("frames") or {}
    ball = neg = skip = 0
    for entry in frames.values():
        st = (entry or {}).get("status")
        if st == "ball":
            ball += 1
        elif st == "negative":
            neg += 1
        elif st == "skip":
            skip += 1
    return {
        "ball": ball,
        "negative": neg,
        "skip": skip,
        "done": ball + neg + skip,
    }


def video_detail(video_id: str) -> dict[str, Any]:
    meta = _video_meta(video_id)
    annot = _load_annot(video_id)
    counts = _frame_counts(annot)
    n = int(meta.get("n_frames") or 0)
    return {**meta, **counts, "todo": max(0, n - counts["done"]) if n else 0}


def _discover_ids() -> list[str]:
    """Training videos folder + saved Watch clips (left cam) + sample demos."""
    ids: list[str] = []
    _ensure_dirs()
    for path in sorted(VIDEOS_DIR.glob("*.mp4")):
        ids.append(path.name)

    if SAVED_DIR.is_dir():
        for folder in sorted(SAVED_DIR.iterdir(), reverse=True):
            if not folder.is_dir():
                continue
            left = folder / "left.mp4"
            if left.is_file():
                ids.append(f"saved/{folder.name}/left.mp4")

    # Built-in demo clips (practice labeling)
    if SAMPLES_DIR.is_dir():
        for demo_dir in sorted(SAMPLES_DIR.glob("demo_*")):
            left = demo_dir / "left.mp4"
            if left.is_file():
                rel = left.relative_to(SAMPLES_DIR).as_posix()
                ids.append(f"demo/{rel}")

    return ids


def _saved_meta_for_id(video_id: str) -> dict[str, Any]:
    if not video_id.startswith("saved/"):
        return {}
    parts = video_id.split("/")
    if len(parts) < 2:
        return {}
    from scorejury.clip_catalog import read_meta

    return read_meta(SAVED_DIR / parts[1])


def list_videos() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for vid in _discover_ids():
        try:
            detail = video_detail(vid)
        except Exception:  # noqa: BLE001
            detail = {
                "id": vid,
                "name": vid,
                "file": Path(vid).name,
                "source": _source_kind(vid),
                "n_frames": 0,
                "fps": 0,
                "width": 0,
                "height": 0,
                "ball": 0,
                "negative": 0,
                "skip": 0,
                "done": 0,
                "todo": 0,
            }
        if vid.startswith("saved/"):
            meta = _saved_meta_for_id(vid)
            from scorejury.clip_catalog import classify_from_meta

            cats = classify_from_meta(meta)
            title = str(meta.get("title") or "").strip()
            if title:
                detail["name"] = title
            detail["place"] = cats["place"]
            detail["outcome"] = cats["outcome"]
            detail["verdict"] = cats["verdict"]
            detail["good_for_negatives"] = cats["outcome"] == "no_ball"
        out.append(detail)
    return out


def dataset_stats() -> dict[str, Any]:
    _ensure_dirs()
    train_imgs = list(YOLO_IMG.glob("*.jpg")) + list(YOLO_IMG.glob("*.png"))
    n_neg = 0
    n_box = 0
    # Polled while training runs: sizes tell empty from boxed without reading files
    sizes = {p.name[:-4]: p.stat().st_size for p in os.scandir(YOLO_LBL) if p.name.endswith(".txt")}
    for img in train_imgs:
        size = sizes.get(img.stem)
        if size is None:
            continue
        if size < 8:  # shorter than any "class cx cy w h" line
            n_neg += 1
        else:
            n_box += 1
    model = MODELS_DIR / "football_yolov8n.pt"
    return {
        "train_images": len(train_imgs),
        "with_ball": n_box,
        "negatives": n_neg,
        "videos": len(list(VIDEOS_DIR.glob("*.mp4"))),
        "model_exists": model.is_file(),
        "model_path": str(model) if model.is_file() else None,
    }


def read_frame(video_id: str, frame_i: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Return BGR frame and status for 0-based frame index."""
    meta = _video_meta(video_id)
    n = int(meta["n_frames"] or 0)
    if frame_i < 0 or (n and frame_i >= n):
        raise IndexError(f"Frame {frame_i} out of range (0..{max(0, n - 1)})")
    with _lock:
        cap = _open_cap_locked(video_id)
        # Seeking decodes again from the last key frame; the next frame is free
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame_i:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_i))
        ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError(f"Could not read frame {frame_i}")
    annot = _load_annot(video_id)
    entry = (annot.get("frames") or {}).get(str(frame_i)) or {}
    return frame, {
        "frame_i": frame_i,
        "n_frames": n,
        "status": entry.get("status") or "",
        "file": entry.get("file") or "",
        "boxes": entry.get("boxes") or [],
    }


def encode_jpeg(frame: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def strip_status(video_id: str, start: int, count: int) -> list[dict[str, Any]]:
    meta = _video_meta(video_id)
    n = int(meta["n_frames"] or 0)
    annot = _load_annot(video_id)
    frames = annot.get("frames") or {}
    start = max(0, int(start))
    count = max(1, min(int(count), 400))
    out: list[dict[str, Any]] = []
    for i in range(start, min(n, start + count) if n else start):
        entry = frames.get(str(i)) or {}
        out.append(
            {
                "i": i,
                "status": entry.get("status") or "",
                "boxes": entry.get("boxes") or [],
            }
        )
    return out


def overview(video_id: str, buckets: int = 180) -> dict[str, Any]:
    """Coarse whole-video status for the progress overview bar."""
    meta = _video_meta(video_id)
    n = int(meta["n_frames"] or 0)
    frames = (_load_annot(video_id).get("frames") or {})
    buckets = max(1, min(int(buckets), 400))
    out: list[dict[str, Any]] = []
    if n <= 0:
        return {"buckets": out, "n_frames": 0}
    for b in range(buckets):
        i0 = int(b * n / buckets)
        i1 = max(i0 + 1, int((b + 1) * n / buckets))
        st = ""
        for i in range(i0, min(i1, n)):
            s = (frames.get(str(i)) or {}).get("status") or ""
            if s == "ball":
                st = "ball"
                break
            if s == "negative":
                st = "negative"
            elif s == "skip" and st == "":
                st = "skip"
        out.append({"i": i0, "status": st})
    return {"buckets": out, "n_frames": n}


def labels_map(video_id: str) -> dict[str, Any]:
    """Full per-frame status map for the Train timeline UI."""
    meta = _video_meta(video_id)
    n = int(meta["n_frames"] or 0)
    frames = (_load_annot(video_id).get("frames") or {})
    labels: dict[str, str] = {}
    boxes: dict[str, list] = {}
    counts = {"ball": 0, "negative": 0, "skip": 0, "todo": n}
    for key, entry in frames.items():
        if not isinstance(entry, dict):
            continue
        st = str(entry.get("status") or "")
        if st not in ("ball", "negative", "skip"):
            continue
        labels[str(key)] = st
        if entry.get("boxes"):
            boxes[str(key)] = entry["boxes"]
        if st in counts:
            counts[st] += 1
    counts["todo"] = max(0, n - (counts["ball"] + counts["negative"] + counts["skip"]))
    counts["done"] = counts["ball"] + counts["negative"] + counts["skip"]
    return {
        "n_frames": n,
        "labels": labels,
        "boxes": boxes,
        "counts": counts,
    }


def _stem_for(video_id: str, frame_i: int, kind: str) -> str:
    base = (
        video_id.replace("\\", "/")
        .replace("/", "__")
        .replace(".mp4", "")
        .replace(".", "_")
    )
    if kind == "negative":
        return f"neg_{base}_f{frame_i:06d}"
    return f"{base}_f{frame_i:06d}"


def _normalized_box(box: dict[str, float] | None) -> tuple[float, float, float, float]:
    """{x, y, w, h} from the page → YOLO (centre x, centre y, w, h), kept in frame."""
    if not box:
        raise ValueError("Draw a box around the ball first")
    x, y, bw, bh = (float(box.get(k, 0)) for k in ("x", "y", "w", "h"))
    if not all(map(math.isfinite, (x, y, bw, bh))) or bw <= 0 or bh <= 0:
        raise ValueError("Box is empty — drag around the ball")
    x1, x2 = (max(0.0, min(1.0, v)) for v in (x, x + bw))
    y1, y2 = (max(0.0, min(1.0, v)) for v in (y, y + bh))
    if x2 - x1 < 0.002 or y2 - y1 < 0.002:
        raise ValueError("Box is too small")
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def _remove_train_files(stem: str) -> None:
    for folder in (YOLO_IMG, YOLO_LBL, RAW_DIR, NEG_DIR):
        for ext in (".jpg", ".png", ".txt"):
            p = folder / f"{stem}{ext}"
            if p.is_file():
                p.unlink(missing_ok=True)


def label_frame(
    video_id: str,
    frame_i: int,
    action: str,
    box: dict[str, float] | None = None,
) -> dict[str, Any]:
    """See _label_frame_locked. One label is saved at a time."""
    with _annot_lock:
        return _label_frame_locked(video_id, frame_i, action, box)


def _label_frame_locked(
    video_id: str,
    frame_i: int,
    action: str,
    box: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    action: ball | negative | skip | clear
    box: {x, y, w, h} normalized 0–1 relative to full frame (xywh top-left).
    """
    action = (action or "").strip().lower()
    if action not in ("ball", "negative", "skip", "clear"):
        raise ValueError("action must be ball, negative, skip, or clear")

    # Check the box before touching what is saved: the old label is deleted below
    norm = _normalized_box(box) if action == "ball" else None
    _ensure_dirs()
    frame, _info = read_frame(video_id, frame_i)
    h, w = frame.shape[:2]
    annot = _load_annot(video_id)
    frames = annot.setdefault("frames", {})
    old = frames.get(str(frame_i)) or {}
    if old.get("file"):
        _remove_train_files(str(old["file"]))

    if action == "clear":
        frames.pop(str(frame_i), None)
        _save_annot(video_id, annot)
        return {"frame_i": frame_i, "status": "", "file": "", "boxes": []}

    if action == "skip":
        frames[str(frame_i)] = {"status": "skip"}
        _save_annot(video_id, annot)
        return {"frame_i": frame_i, "status": "skip", "file": "", "boxes": []}

    stem = _stem_for(video_id, frame_i, action)
    img_path = YOLO_IMG / f"{stem}.jpg"
    lbl_path = YOLO_LBL / f"{stem}.txt"
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]

    if action == "negative":
        if not cv2.imwrite(str(img_path), frame, encode_params):
            raise RuntimeError("Failed to write image")
        neg_copy = NEG_DIR / f"{stem}.jpg"
        cv2.imwrite(str(neg_copy), frame, encode_params)
        lbl_path.write_text("", encoding="utf-8")
        frames[str(frame_i)] = {"status": "negative", "file": stem, "boxes": []}
        _save_annot(video_id, annot)
        return {"frame_i": frame_i, "status": "negative", "file": stem, "boxes": []}

    assert norm is not None
    cx, cy, nw, nh = norm

    if not cv2.imwrite(str(img_path), frame, encode_params):
        raise RuntimeError("Failed to write image")
    raw_copy = RAW_DIR / f"{stem}.jpg"
    cv2.imwrite(str(raw_copy), frame, encode_params)
    lbl_path.write_text(f"{CLASS_ID} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n", encoding="utf-8")
    boxes = [[round(cx, 6), round(cy, 6), round(nw, 6), round(nh, 6)]]
    frames[str(frame_i)] = {"status": "ball", "file": stem, "boxes": boxes}
    _save_annot(video_id, annot)
    return {"frame_i": frame_i, "status": "ball", "file": stem, "boxes": boxes, "size": [w, h]}


def next_todo(video_id: str, after: int = -1) -> int | None:
    meta = _video_meta(video_id)
    n = int(meta["n_frames"] or 0)
    annot = _load_annot(video_id)
    frames = annot.get("frames") or {}
    start = max(0, int(after) + 1)
    for i in range(start, n):
        if not (frames.get(str(i)) or {}).get("status"):
            return i
    for i in range(0, min(start, n)):
        if not (frames.get(str(i)) or {}).get("status"):
            return i
    return None


def _video_id_from_annot_path(path: Path) -> str:
    """``football_000002.mp4.json`` / ``saved__x__left.mp4.json`` → video id."""
    name = path.name
    if name.endswith(".json"):
        name = name[: -len(".json")]
    return name.replace("__", "/")


def _materialize_labeled_frame(video_id: str, frame_i: int, entry: dict[str, Any]) -> bool:
    """
    Write YOLO img+lbl for a ball/negative annot entry if missing.

    Returns True when something was written. Skip frames never produce train files.
    """
    st = str(entry.get("status") or "")
    if st not in ("ball", "negative"):
        return False
    stem = str(entry.get("file") or "") or _stem_for(video_id, frame_i, st)
    img_path = YOLO_IMG / f"{stem}.jpg"
    lbl_path = YOLO_LBL / f"{stem}.txt"
    need_img = not img_path.is_file()
    need_lbl = not lbl_path.is_file()
    if st == "ball" and lbl_path.is_file() and not lbl_path.read_text(encoding="utf-8").strip():
        need_lbl = True
    if not need_img and not need_lbl:
        return False

    frame, _ = read_frame(video_id, frame_i)
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    if need_img:
        if not cv2.imwrite(str(img_path), frame, encode_params):
            raise RuntimeError(f"Failed to write {img_path.name}")
        if st == "negative":
            cv2.imwrite(str(NEG_DIR / f"{stem}.jpg"), frame, encode_params)
        else:
            cv2.imwrite(str(RAW_DIR / f"{stem}.jpg"), frame, encode_params)

    if need_lbl:
        if st == "negative":
            lbl_path.write_text("", encoding="utf-8")
        else:
            boxes = entry.get("boxes") or []
            if not boxes:
                raise ValueError(f"{video_id} f{frame_i}: ball label has no box")
            cx, cy, nw, nh = (float(x) for x in boxes[0][:4])
            lbl_path.write_text(
                f"{CLASS_ID} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n",
                encoding="utf-8",
            )
    # Keep annot file stem in sync if it was missing
    if not entry.get("file"):
        with _annot_lock:
            annot = _load_annot(video_id)
            fr = (annot.get("frames") or {}).get(str(frame_i))
            if isinstance(fr, dict):
                fr["file"] = stem
                _save_annot(video_id, annot)
    return True


def ensure_yolo_from_annot() -> dict[str, Any]:
    """
    Walk every annotate/*.json and make sure ball/negative frames exist under
    yolo/train/{images,labels}. Safe to call before Train — labeling already
    write-through; this only repairs gaps so training never misses saved work.
    """
    _ensure_dirs()
    written = 0
    checked = 0
    missing_video = 0
    errors: list[str] = []
    for annot_path in sorted(ANNOT_DIR.glob("*.json")):
        vid = _video_id_from_annot_path(annot_path)
        try:
            _video_path(vid)
        except (FileNotFoundError, ValueError):
            missing_video += 1
            continue
        try:
            data = _load_annot(vid)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{vid}: {exc}")
            continue
        frames = data.get("frames") or {}
        for key, entry in frames.items():
            if not isinstance(entry, dict):
                continue
            if str(entry.get("status") or "") not in ("ball", "negative"):
                continue
            checked += 1
            try:
                fi = int(key)
            except (TypeError, ValueError):
                continue
            try:
                if _materialize_labeled_frame(vid, fi, entry):
                    written += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{vid} f{fi}: {exc}")
    return {
        "checked": checked,
        "written": written,
        "missing_video": missing_video,
        "errors": errors[:12],
    }


def skip_static_frames(
    video_id: str,
    *,
    pad: int = 2,
    diff_thresh: int = 22,
    min_motion_frac: float = 0.0007,
    min_motion_px: int = 40,
) -> dict[str, Any]:
    """
    Mark unlabeled static frames as skip using frame-to-frame motion.

    Keeps frames with moving objects (and a few neighbours) so Train only
    asks you to label motion. Never overwrites ball / negative / existing skip.
    """
    path = _video_path(video_id)
    # Own capture so we can scan sequentially without fighting the frame cache
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path.name}")

    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n <= 0:
            # Some containers report 0 — fall back to meta / read until fail
            n = int(_video_meta(video_id).get("n_frames") or 0)

        motion = [False] * max(n, 1)
        prev_small: np.ndarray | None = None
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if n > 0 and i >= n:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape[:2]
            scale = min(1.0, 320.0 / float(max(w, 1)))
            if scale < 0.999:
                small = cv2.resize(
                    gray,
                    (max(1, int(w * scale)), max(1, int(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                small = gray
            small = cv2.GaussianBlur(small, (5, 5), 0)
            if prev_small is not None and prev_small.shape == small.shape:
                diff = cv2.absdiff(small, prev_small)
                _, bw = cv2.threshold(diff, int(diff_thresh), 255, cv2.THRESH_BINARY)
                bw = cv2.morphologyEx(
                    bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                )
                changed = int(np.count_nonzero(bw))
                pix = int(bw.size) or 1
                if changed >= int(min_motion_px) and (changed / pix) >= float(min_motion_frac):
                    if i < len(motion):
                        motion[i] = True
                    if i - 1 >= 0:
                        motion[i - 1] = True
            prev_small = small
            i += 1
            if n <= 0 and i > 200000:
                break

        if n <= 0:
            n = i
            if len(motion) < n:
                motion.extend([False] * (n - len(motion)))
            motion = motion[:n]

        # Temporal pad so ball entry/exit isn't cut mid-flight
        keep = list(motion)
        p = max(0, int(pad))
        for idx, hit in enumerate(motion):
            if not hit:
                continue
            for j in range(max(0, idx - p), min(n, idx + p + 1)):
                keep[j] = True

        skipped = 0
        kept_todo = 0
        already = 0
        with _annot_lock:
            annot = _load_annot(video_id)
            frames = annot.setdefault("frames", {})
            for fi in range(n):
                entry = frames.get(str(fi)) or {}
                st = str(entry.get("status") or "")
                if st in ("ball", "negative", "skip"):
                    already += 1
                    continue
                if keep[fi]:
                    kept_todo += 1
                    continue
                frames[str(fi)] = {"status": "skip", "auto": "static"}
                skipped += 1
            _save_annot(video_id, annot)
        nxt = next_todo(video_id, after=-1)
        return {
            "video_id": video_id,
            "n_frames": n,
            "skipped": skipped,
            "kept_todo": kept_todo,
            "already_labeled": already,
            "motion_frames": int(sum(1 for x in keep if x)),
            "next_todo": nxt,
        }
    finally:
        cap.release()


def train_status() -> dict[str, Any]:
    global _train_proc, _train_finished
    running = _train_proc is not None and _train_proc.poll() is None
    if _train_proc is not None and not running and _train_finished is None:
        code = _train_proc.returncode
        _train_finished = {
            "ok": code == 0,
            "code": code,
            "finished_at": time.time(),
        }
    return {
        "running": running,
        "started_at": _train_started or None,
        "log_tail": _train_log[-40:],
        "last": _train_finished,
        "stats": dataset_stats(),
    }


def start_train() -> dict[str, Any]:
    with _train_lock:  # a double click must not start two
        return _start_train_locked()


def _start_train_locked() -> dict[str, Any]:
    global _train_proc, _train_log, _train_started, _train_finished
    st = train_status()
    if st["running"]:
        raise RuntimeError("Training is already running")
    # Repair any ball/negative annot entries missing YOLO files before counting
    sync = ensure_yolo_from_annot()
    stats = dataset_stats()
    if stats["train_images"] < 1:
        raise RuntimeError("No training images yet — label some frames first")
    if not TRAIN_SCRIPT.is_file():
        raise RuntimeError(f"Missing {TRAIN_SCRIPT}")

    _train_log = []
    _train_finished = None
    _train_started = time.time()
    if sync.get("written"):
        _train_log.append(
            f"Synced {sync['written']} labeled frame(s) from annotate/ → yolo/train"
        )
    if sync.get("errors"):
        for err in sync["errors"][:5]:
            _train_log.append(f"sync warn: {err}")

    def _reader(proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            text = line.rstrip()
            if text:
                _train_log.append(text)
                if len(_train_log) > 200:
                    del _train_log[:50]

    proc = subprocess.Popen(
        [sys.executable, str(TRAIN_SCRIPT)],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    _train_proc = proc
    threading.Thread(target=_reader, args=(proc,), daemon=True).start()
    status = train_status()
    status["sync"] = sync
    status["stats"] = stats
    return status
