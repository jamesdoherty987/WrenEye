"""Ground-truth labels for events / kept runs / demos."""

from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path
from typing import Any

from scorejury.fsio import is_inside, set_aside_broken, write_json_atomic

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LABELS_PATH = PROJECT_ROOT / "exports" / "stereo" / "labels.json"
SAVED_DIR = PROJECT_ROOT / "exports" / "stereo" / "saved"
MANIFEST_PATH = PROJECT_ROOT / "samples" / "validation" / "manifest.json"

VALID_LABELS = ("goal", "wide", "post", "no_cross", "no_ball", "other", "discard")
# The labels a Call can be checked against
CALL_LABELS = ("goal", "wide", "post", "no_cross")

_lock = threading.RLock()
_cache: tuple[tuple[Path, int, int], dict[str, Any]] | None = None
_KEEP: Any = object()  # "leave what is already stored"


def _load() -> dict[str, Any]:
    """The label file, re-read only when it changed. Callers must not edit it."""
    global _cache
    with _lock:
        try:
            st = LABELS_PATH.stat()
        except OSError:
            return {"schema": 1, "labels": {}}
        key = (LABELS_PATH, st.st_mtime_ns, st.st_size)
        if _cache is not None and _cache[0] == key:
            return _cache[1]
        try:
            data = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("not a label file")
        except OSError:
            raise
        except ValueError:
            # Starting afresh over a damaged file would wipe every label in it
            set_aside_broken(LABELS_PATH)
            return {"schema": 1, "labels": {}}
        if not isinstance(data.get("labels"), dict):
            data["labels"] = {}
        _cache = (key, data)
        return data


def _save(data: dict[str, Any]) -> None:
    global _cache
    write_json_atomic(LABELS_PATH, data)
    _cache = None


def get_label(item_id: str) -> dict[str, Any] | None:
    return _load()["labels"].get(item_id)


def set_label(
    item_id: str,
    label: str,
    *,
    note: str = "",
    source: str = "event",
    auto_call: str = "",
    call_correct: bool | None = _KEEP,
    title: str = "",
) -> dict[str, Any]:
    """`call_correct`: None means "not sure"; leave it out to keep the stored one."""
    lab = (label or "").strip().lower().replace(" ", "_").replace("-", "_")
    if lab in ("no_goal", "nocross"):
        lab = "no_cross"
    if lab in ("on_post", "onpost"):
        lab = "post"
    if lab in ("noball", "empty", "negative", "false_trigger"):
        lab = "no_ball"
    if lab in ("point",):
        lab = "goal"
    if lab not in VALID_LABELS:
        raise ValueError(f"label must be one of {', '.join(VALID_LABELS)}")
    with _lock:
        data = copy.deepcopy(_load())
        prev = data["labels"].get(item_id) or {}
        entry = {
            "label": lab,
            "note": (note or "").strip() if note is not None else str(prev.get("note") or ""),
            "source": source,
            "auto_call": (auto_call or "").strip().lower() or str(prev.get("auto_call") or ""),
            "call_correct": prev.get("call_correct") if call_correct is _KEEP else call_correct,
            "title": (title or "").strip() or str(prev.get("title") or ""),
        }
        data["labels"][item_id] = entry
        _save(data)
    return entry


def all_labels() -> dict[str, Any]:
    return dict(_load()["labels"])


def _pair_for(item_id: str) -> tuple[Path, Path] | None:
    """The two camera videos of a kept clip, without drawings on them if we have those."""
    folder = SAVED_DIR / item_id
    if not is_inside(SAVED_DIR, folder):
        return None
    for names in (("left_clean.mp4", "right_clean.mp4"), ("left.mp4", "right.mp4")):
        left, right = (folder / n for n in names)
        if left.is_file() and right.is_file():
            return left, right
    return None


def progress() -> dict[str, int]:
    labels = all_labels()
    labeled = sum(1 for v in labels.values() if v.get("label") and v["label"] != "discard")
    return {"labeled": labeled, "total_entries": len(labels)}


def sync_to_manifest(item_ids: list[str] | None = None) -> dict[str, Any]:
    """
    Merge selected labels into samples/validation/manifest.json.

    Only shots tools/validate_shots.py can run are added: a kept clip with both
    camera videos (or one already listed), labelled with something a Call can be.
    """
    labels = all_labels()
    ids = item_ids if item_ids is not None else list(labels.keys())
    if MANIFEST_PATH.is_file():
        try:
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {"schema": 1, "shots": []}
    else:
        manifest = {"schema": 1, "shots": []}
    shots = {str(s.get("id")): s for s in manifest.get("shots", []) if s.get("id")}
    added = skipped = 0
    for iid in ids:
        entry = labels.get(iid)
        if not entry or entry.get("label") not in CALL_LABELS:
            skipped += 1
            continue
        shot = shots.get(iid) or {"id": iid}
        if not (shot.get("left") and shot.get("right")):
            pair = _pair_for(iid)
            if pair is None:
                skipped += 1
                continue
            base = MANIFEST_PATH.parent
            shot["left"], shot["right"] = (
                Path(os.path.relpath(p, base)).as_posix() for p in pair
            )
        shot["expected_call"] = str(entry["label"]).upper()
        if "notes" not in shot and entry.get("note"):
            shot["notes"] = entry["note"]
        shots[iid] = shot
        added += 1
    manifest["shots"] = list(shots.values())
    write_json_atomic(MANIFEST_PATH, manifest)
    return {"synced": added, "skipped": skipped, "manifest": str(MANIFEST_PATH)}
