"""Reusable clip categories: place → outcome → verdict (virtual folders)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from scorejury.fsio import write_json_atomic

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = PROJECT_ROOT / "exports" / "stereo" / "categories.json"
SAVED_DIR = PROJECT_ROOT / "exports" / "stereo" / "saved"

# Built-in outcomes (call / clip type). Users can still add custom places.
DEFAULT_PLACES = ["indoors", "outdoors"]
OUTCOMES = (
    ("goal", "Point"),
    ("wide", "Wide"),
    ("post", "Off the post"),
    ("no_cross", "Still in play"),
    ("no_ball", "No ball"),  # motion / bird / false trigger — great for Train negatives
    ("other", "Other"),
)
VERDICTS = (
    ("correct", "Correct"),
    ("incorrect", "Incorrect"),
    ("unsure", "Unsure"),
)

_OUTCOME_IDS = {o[0] for o in OUTCOMES}
_VERDICT_IDS = {v[0] for v in VERDICTS}


def _slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return s[:48] or ""


def _load_catalog() -> dict[str, Any]:
    if CATALOG_PATH.is_file():
        try:
            data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                places = data.get("places")
                if isinstance(places, list):
                    cleaned = []
                    seen: set[str] = set()
                    for p in places:
                        slug = _slug(str(p))
                        if slug and slug not in seen:
                            seen.add(slug)
                            cleaned.append(slug)
                    return {"places": cleaned or list(DEFAULT_PLACES)}
        except (OSError, json.JSONDecodeError):
            pass
    return {"places": list(DEFAULT_PLACES)}


def _save_catalog(data: dict[str, Any]) -> None:
    write_json_atomic(CATALOG_PATH, data)


def list_places() -> list[str]:
    return list(_load_catalog()["places"])


def add_place(name: str) -> str:
    slug = _slug(name)
    if not slug:
        raise ValueError("Place name is empty")
    data = _load_catalog()
    places: list[str] = list(data["places"])
    if slug not in places:
        places.append(slug)
        places.sort()
        data["places"] = places
        _save_catalog(data)
    return slug


def normalize_outcome(raw: str | None) -> str:
    s = (raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if s in ("point", "goal"):
        return "goal"
    if s in ("no_goal", "nocross", "none"):
        return "no_cross"
    if s in ("on_post", "onpost"):
        return "post"
    if s in ("noball", "empty", "negative", "false_trigger"):
        return "no_ball"
    if s in _OUTCOME_IDS:
        return s
    return ""


def normalize_verdict(raw: str | bool | None) -> str:
    if raw is True:
        return "correct"
    if raw is False:
        return "incorrect"
    if raw is None:
        return "unsure"
    s = str(raw).strip().lower()
    if s in ("1", "true", "yes", "y", "correct", "ok"):
        return "correct"
    if s in ("0", "false", "no", "n", "incorrect", "wrong"):
        return "incorrect"
    if s in _VERDICT_IDS:
        return s
    return "unsure"


def verdict_to_bool(verdict: str) -> bool | None:
    v = normalize_verdict(verdict)
    if v == "correct":
        return True
    if v == "incorrect":
        return False
    return None


def catalog_public() -> dict[str, Any]:
    return {
        "places": list_places(),
        "outcomes": [{"id": i, "title": t} for i, t in OUTCOMES],
        "verdicts": [{"id": i, "title": t} for i, t in VERDICTS],
    }


def read_meta(folder: Path) -> dict[str, Any]:
    mp = folder / "meta.json"
    if not mp.is_file():
        return {}
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_meta_fields(folder: Path, **fields: Any) -> dict[str, Any]:
    meta = {**read_meta(folder), **fields}
    write_json_atomic(folder / "meta.json", meta)
    return meta


def classify_from_meta(meta: dict[str, Any], lab: dict[str, Any] | None = None) -> dict[str, str]:
    """Resolve place / outcome / verdict for UI browsing."""
    place = _slug(str(meta.get("place") or "")) or "uncategorized"
    outcome = normalize_outcome(
        str(meta.get("outcome") or meta.get("truth_label") or (lab or {}).get("label") or "")
    ) or "unlabeled"
    verdict = normalize_verdict(
        meta.get("verdict")
        if meta.get("verdict") is not None
        else meta.get("call_correct")
        if meta.get("call_correct") is not None
        else (lab or {}).get("call_correct")
    )
    return {"place": place, "outcome": outcome, "verdict": verdict}


def apply_categories(
    folder: Path,
    *,
    place: str = "",
    outcome: str = "",
    verdict: str = "",
    title: str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    place_slug = _slug(place) if place else ""
    if place_slug:
        add_place(place_slug)
    out = normalize_outcome(outcome) if outcome else ""
    fields: dict[str, Any] = {}
    if place_slug:
        fields["place"] = place_slug
    if out:
        fields["outcome"] = out
        fields["truth_label"] = out
    if verdict is not None and str(verdict) != "":
        verd = normalize_verdict(verdict)
        fields["verdict"] = verd
        fields["call_correct"] = verdict_to_bool(verd)
    if title is not None:
        fields["title"] = title.strip()
    if note is not None:
        fields["operator_note"] = note.strip()
    return write_meta_fields(folder, **fields)
