"""
Which way each camera really points, worked out from the Align post clicks.

Posts are vertical, so in the image the far and near post lines meet at the
"straight up" vanishing point. That gives tilt and roll. The far post then sits
at a known bearing, which gives pan. The side on which each camera sees its own
post says whether the cameras stand behind the goal or in front of it. The
baseline and the distance to the posts are inputs only, never estimated.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Sequence

import numpy as np

from scorejury.stereo_calibrate import intrinsics_for_side, make_proj_for_side

MIN_POST_SPREAD_DEG = 20.0   # post lines closer than this don't fix "up"
TILT_RANGE_DEG = (20.0, 85.0)
MAX_PAN_OFF_DEG = 45.0       # from aiming straight at the far post
MAX_ROLL_DEG = 60.0
FRONT_MIN = 0.05             # near post must be clearly on the through side


class CamAngles(NamedTuple):
    pan: float
    tilt: float
    roll: float
    near_z: float = 0.0  # which way the near post lies: + field, − through


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def solve_cam_angles(
    far: Sequence[Sequence[float]],
    near: Sequence[Sequence[float]],
    K: np.ndarray,
    cam_pos: np.ndarray,
) -> CamAngles | None:
    """Angles in `make_proj_matrix` convention, or None if the clicks can't tell."""
    if len(far) < 2 or len(near) < 2:
        return None
    Ki = np.linalg.inv(K)
    f_lo, f_hi, n_lo, n_hi = (
        _unit(Ki @ np.array([float(p[0]), float(p[1]), 1.0]))
        for p in (far[0], far[1], near[0], near[1])
    )
    # Each post and the camera span a plane; both planes contain "up"
    n_far, n_near = np.cross(f_lo, f_hi), np.cross(n_lo, n_hi)
    if min(np.linalg.norm(n_far), np.linalg.norm(n_near)) < 1e-4:
        return None
    up = np.cross(_unit(n_far), _unit(n_near))
    if np.linalg.norm(up) < math.sin(math.radians(MIN_POST_SPREAD_DEG)):
        return None
    up = _unit(up)
    if up @ (f_hi - f_lo) < 0.0:
        up = -up

    tilt = math.degrees(math.asin(float(np.clip(up[2], -1.0, 1.0))))
    roll_r = math.atan2(-up[0], -up[1])
    level_right = np.array([math.cos(roll_r), -math.sin(roll_r), 0.0])
    level_ahead = _unit(np.array([0.0, 0.0, 1.0]) - up[2] * up)
    off = math.degrees(math.atan2(float(f_lo @ level_right), float(f_lo @ level_ahead)))
    roll = math.degrees(roll_r)
    if (
        not TILT_RANGE_DEG[0] <= tilt <= TILT_RANGE_DEG[1]
        or abs(off) > MAX_PAN_OFF_DEG
        or abs(roll) > MAX_ROLL_DEG
    ):
        return None
    # Far post stands at (−cam x, 0): same spacing either side of centre
    bearing = math.degrees(math.atan2(-2.0 * float(cam_pos[0]), -float(cam_pos[2])))
    pan = bearing - off
    near_off = math.atan2(float(n_lo @ level_right), float(n_lo @ level_ahead))
    level = math.hypot(float(n_lo @ level_right), float(n_lo @ level_ahead))
    return CamAngles(pan, tilt, roll, level * math.cos(math.radians(pan) + near_off))


def solve_rig_angles(
    clicks,
    *,
    pos_l: np.ndarray,
    pos_r: np.ndarray,
    focal_l: float,
    focal_r: float,
    wh_l: tuple[int, int],
    wh_r: tuple[int, int],
) -> tuple[CamAngles, CamAngles] | None:
    """Both cameras, or None. Clicks and focals are at `wh_l` / `wh_r` size."""
    if clicks is None or not clicks.both_posts_ready():
        return None
    left = solve_cam_angles(
        clicks.exact("far_l"), clicks.exact("near_l"), intrinsics_for_side("left", focal_l, *wh_l), pos_l,
    )
    right = solve_cam_angles(
        clicks.exact("far_r"), clicks.exact("near_r"), intrinsics_for_side("right", focal_r, *wh_r), pos_r,
    )
    if left is None or right is None:
        return None
    if clicks.near_edges:  # taken to be behind the goal, as Setup says
        return left._replace(near_z=0.0), right._replace(near_z=0.0)
    return left, right


def cams_in_front(angles: tuple[CamAngles, CamAngles] | None) -> bool:
    """Both cameras see their own post on the through side of them."""
    return angles is not None and max(a.near_z for a in angles) < -FRONT_MIN


def stereo_projs(
    clicks,
    *,
    pos_l: np.ndarray,
    pos_r: np.ndarray,
    nominal: tuple[float, float, float],
    focal_l: float,
    focal_r: float,
    wh_l: tuple[int, int],
    wh_r: tuple[int, int],
    click_wh: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    P1, P2 for triangulation at frame size `wh_l` / `wh_r`.

    Uses the angles the post clicks show; `nominal` (pan L, pan R, tilt) until
    the posts are aligned. `click_wh` is the size the posts were clicked at.
    """
    cw_l = cw_r = click_wh
    if click_wh is None:
        cw_l, cw_r = wh_l, wh_r
    at_click = dict(
        focal_l=focal_l * cw_l[0] / wh_l[0], focal_r=focal_r * cw_r[0] / wh_r[0],
        wh_l=cw_l, wh_r=cw_r,
    )
    angles = solve_rig_angles(clicks, pos_l=pos_l, pos_r=pos_r, **at_click)
    if cams_in_front(angles):
        # Same distance from the posts, other side of the line
        pos_l, pos_r = (np.array([p[0], p[1], abs(p[2])]) for p in (pos_l, pos_r))
        angles = solve_rig_angles(clicks, pos_l=pos_l, pos_r=pos_r, **at_click)
    left, right = angles or (
        CamAngles(nominal[0], nominal[2], 0.0), CamAngles(nominal[1], nominal[2], 0.0),
    )
    return (
        make_proj_for_side("left", pos_l, left.pan, left.tilt, focal_l, *wh_l, left.roll),
        make_proj_for_side("right", pos_r, right.pan, right.tilt, focal_r, *wh_r, right.roll),
    )


def angles_note(angles: tuple[CamAngles, CamAngles] | None) -> str:
    if angles is None:
        return "Camera angles: default (clicks can't fix them)"
    return "Camera angles: " + " · ".join(
        f"{side} tilt {a.tilt:.0f}° roll {a.roll:+.0f}°" for side, a in zip("LR", angles)
    ) + (" · cameras in front of the goal" if cams_in_front(angles) else "")
