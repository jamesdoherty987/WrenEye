"""Structured API / pipeline errors for the React UI."""

from __future__ import annotations

import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AppError(Exception):
    code: str
    title: str
    detail: str = ""
    hint: str = ""
    status: int = 400
    log_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "title": self.title,
            "detail": self.detail or self.title,
            "hint": self.hint,
            "log_id": self.log_id,
        }


def err(
    code: str,
    title: str,
    detail: str = "",
    *,
    hint: str = "",
    status: int = 400,
) -> AppError:
    return AppError(code=code, title=title, detail=detail or title, hint=hint, status=status)


def cam_open_failed(why: str = "") -> AppError:
    if why.startswith("No cameras found"):
        why = "No cameras found."  # the rest is advice for the command line
    return err(
        "CAM_OPEN_FAILED",
        "Could not open the cameras",
        why or "No picture from the cameras.",
        hint="Plug both USB cameras into this computer, close other camera apps, then try again.",
    )


def demo_missing(name: str = "") -> AppError:
    return err(
        "DEMO_MISSING",
        "Demo clip missing",
        f"Need left.mp4 + right.mp4 under samples/{name or 'demo_*'}.",
        hint="Add the pair or pick another demo from the dropdown.",
    )


SOURCE_BUSY = err(
    "SOURCE_BUSY",
    "Source switch in progress",
    "Wait for the current switch to finish.",
    hint="Source bar unlocks when ready.",
    status=409,
)

KEEP_NO_FRAMES = err(
    "KEEP_NO_FRAMES",
    "Nothing to keep",
    "Call already closed — run again.",
    hint="Arm detect or replay a demo, then Keep from the call panel.",
)


def keep_already(path: str = "") -> AppError:
    return err(
        "KEEP_ALREADY",
        "Already kept",
        path or "This call was already saved.",
        hint="Open it under Label → Kept runs.",
        status=200,
    )


BOARD_NOT_FOUND = err(
    "BOARD_NOT_FOUND",
    "Board not found",
    "No ChArUco / checkerboard corners in this frame.",
    hint="Fill more of the frame, flatten lighting, hold steady.",
)


def align_need_more(detail: str = "") -> AppError:
    return err(
        "ALIGN_NEED_MORE_CLICKS",
        "Align not ready",
        detail or "Finish all post clicks first.",
        hint="Follow the coach strip — far then near on each camera.",
    )


def align_wrong_side(side: str) -> AppError:
    return err(
        "ALIGN_WRONG_SIDE",
        "Wrong camera",
        f"Click on the {side} panel for this step.",
        hint="The active side is highlighted in the coach strip.",
    )


PLANE_MISSING = err(
    "PLANE_MISSING",
    "No plane aligned",
    "Align posts before arming detect.",
    hint="Open Calibrate → Plane, or press Align on Live.",
)


def invalid_settings(msg: str = "") -> AppError:
    return err(
        "INVALID_SETTINGS",
        "Invalid settings",
        msg or "One or more fields failed validation.",
        hint="Fix the highlighted fields and save again.",
    )


def wrap_exception(exc: BaseException) -> tuple[AppError, str]:
    """Return (AppError, traceback_text)."""
    if isinstance(exc, AppError):
        return exc, ""
    tb = traceback.format_exc()
    if isinstance(exc, FileNotFoundError):
        return (
            err(
                "NOT_FOUND",
                "Not found",
                str(exc),
                hint="Check the path and try again.",
                status=404,
            ),
            tb,
        )
    if isinstance(exc, ValueError):
        return invalid_settings(str(exc)), tb
    return (
        AppError(
            code="INTERNAL",
            title="Something went wrong",
            detail=str(exc) or exc.__class__.__name__,
            hint="See Activity log for the full traceback.",
            status=500,
        ),
        tb,
    )
