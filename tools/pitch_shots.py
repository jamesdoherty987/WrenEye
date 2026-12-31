"""
The pitch shots: how each ball is kicked, and the light and place it is filmed in.

Used by render_pitch_demo.py. Plain data and maths, so it can be read (and
tested) without Blender. Coordinates: x right, y up the field, z height, metres.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HALF = 3.25             # inner face of each post from the middle
POST_R = 0.075
POST_X = HALF + POST_R
POST_TOP = 11.0         # club posts are usually taller than the 7 m minimum
BAR_H = 2.5
LENS_H = 2.62           # just above the bar; the app's Y = 0
BALL_R = 0.11
G = 9.81
STOP_NET_Y = -9.0
FPS = 60.0
LEAD_S = 1.25           # from the start of a test clip to the ball reaching the line
TAIL_S = 1.05


@dataclass(frozen=True)
class Look:
    """Weather, light and surroundings."""

    title: str
    sun: tuple[float, float] = (40.0, 38.0)     # height, and bearing from up-the-field to the right
    sun_power: float = 3.6
    sun_color: tuple[float, float, float] = (1.0, 0.95, 0.87)
    sky: float = 0.16
    clouds: tuple[float, float] = (0.47, 0.66)  # lower = more cloud
    cloud_color: tuple[float, float, float] = (7.6, 7.6, 7.7)
    flat_sky: tuple[float, float, float] | None = None   # replaces sky and clouds
    lights: float = 0.0                         # floodlights
    mist: float = 0.0
    exposure: float = 0.4
    place: str = "club"                         # club | stadium | town | open
    noise: float = 1.0
    shutter: float = 1 / 500
    rain: bool = False
    sun_in_shot: bool = False


LOOKS = {
    "day": Look("Broken cloud"),
    "clear": Look("Clear sky", sun=(52, 20), clouds=(0.80, 0.95), place="open"),
    "overcast": Look("Overcast", sun_power=0.25, flat_sky=(0.62, 0.66, 0.72), clouds=(0.38, 0.72), exposure=0.1, place="town"),
    "sunset": Look("Low sun", sun=(3, 25), sun_power=2.6, sun_color=(1.0, 0.55, 0.25), sky=0.30, clouds=(0.42, 0.66), cloud_color=(6.2, 3.3, 1.9), exposure=1.5),
    "dusk": Look("Dusk, floodlit", sun_power=0.0, flat_sky=(0.050, 0.075, 0.135), clouds=(0.40, 0.75), lights=0.6, exposure=0.9, noise=2.2, shutter=1 / 300, place="stadium"),
    "night": Look("Night, floodlit", sun_power=0.0, flat_sky=(0.0022, 0.0030, 0.0055), clouds=(0.55, 0.9), lights=1.0, exposure=1.2, noise=3.4, shutter=1 / 250, place="stadium"),
    "mist": Look("Mist", sun_power=0.7, flat_sky=(0.55, 0.58, 0.60), clouds=(0.9, 0.99), mist=0.016, exposure=0.95),
    "rain": Look("Rain", sun_power=0.0, flat_sky=(0.30, 0.33, 0.37), clouds=(0.36, 0.66), exposure=0.5, noise=1.8, rain=True, place="town"),
    "glare": Look("Sun in the lens", sun=(50, 268), clouds=(0.50, 0.70), sun_in_shot=True, place="open"),
    "stadium": Look("Stadium, bright", sun=(46, 325), clouds=(0.52, 0.70), place="stadium"),
}


@dataclass(frozen=True)
class Shot:
    title: str
    x: float            # aimed to cross here, metres from the middle
    height: float       # and this far above the goal cameras
    from_x: float       # where it is kicked
    from_y: float
    speed: float        # towards the goal, m/s
    look: str = "day"
    group: str = "Points"
    about: str = ""
    wobble: float = 0.0     # camera shake, pixels
    birds: int = 0
    flicker: float = 0.0    # floodlight flicker, fraction
    no_ball: bool = False
    limit: str = ""         # why the rig can't be expected to call it
    drag: float = 0.0       # 1/m: air slows the ball by drag × speed²
    curve: float = 0.0      # m/s² to the right all the way, from spin or wind


# The four clips in the demo list
DEMOS = {
    "point": Shot("Point", -0.90, 4.6, 7.0, 33.0, 17.0, about="between the posts"),
    "point_2": Shot("Point, tight", 2.95, 4.0, -9.0, 30.0, 18.0, about="just inside the right post"),
    "wide": Shot("Wide", -3.85, 9.3, 7.8, 33.0, 17.0, about="outside the left post, above its top"),
    "post": Shot("Over the post", 3.325, 8.95, -6.0, 31.0, 16.0, about="straight over the top of the right post"),
}

_OVER = POST_TOP - LENS_H   # top of the posts, as the cameras measure height


def _tests() -> dict[str, Shot]:
    S = Shot
    out = {
        # Pace
        "fast_close_right": S("Flat out past the right camera", 2.70, 3.3, 1.0, 34, 32, "clear", "Fast", "about 3 m from the lens"),
        "fast_close_left": S("Flat out past the left camera", -2.75, 3.4, -4.0, 30, 34, "stadium", "Fast", "about 3 m from the lens"),
        "fast_middle": S("Rocket through the middle", 0.3, 3.9, 0.0, 40, 38, "day", "Fast", "straight between the posts"),
        "fast_wide": S("Rocket wide", 4.6, 9.8, 1.0, 34, 30, "overcast", "Fast", "a metre outside"),
        "fast_night": S("Fast under lights", -1.6, 4.4, 5.0, 36, 33, "night", "Fast", "in the dark"),
        "fast_close_rain": S("Flat out past the camera, in rain", 2.85, 3.5, 6.0, 33, 33, "rain", "Fast", "just inside the near post"),
        "fast_close_sunset": S("Flat out at the left post, low sun", -3.33, 4.0, 3.0, 34, 31, "sunset", "Fast", "straight at the upright"),
        "fast_high": S("Rocket over the top", 1.8, 12.0, -3.0, 38, 30, "stadium", "Fast", "14.6 m up"),
        "slow_drop": S("Dying ball", 0.8, 3.4, 3.0, 17, 8.5, "day", "Slow and dropping", "just makes it over"),
        "steep_drop": S("Dropping out of the sky", -0.6, 4.2, -5.0, 38, 11, "clear", "Slow and dropping", "a very high kick falling steeply"),
        "slow_mist": S("Slow, in mist", 1.5, 4.0, 2.0, 19, 9.5, "mist", "Slow and dropping"),
        # Height
        "high_10": S("Level with the tops", 0.5, 10.0, 3.0, 34, 16, "stadium", "Very high", "12.6 m up"),
        "high_14": S("High over the posts", -1.5, 14.0, 6.0, 34, 16, "day", "Very high", "16.6 m up"),
        "high_18": S("Way over the posts", 1.2, 18.0, -4.0, 36, 16, "clear", "Very high", "20.6 m up"),
        "high_23": S("In the clouds", -0.4, 23.0, 2.0, 38, 16, "overcast", "Very high", "25.6 m up, 9 pixels across"),
        "high_wide": S("High and wide", 5.2, 15.0, -3.0, 34, 16, "day", "Very high", "2 m outside, 17.6 m up"),
        "high_over_post": S("High over the left post", -3.33, 13.0, 5.0, 33, 16, "overcast", "Very high", "right above the upright"),
        "high_night": S("High under lights", 0.9, 12.5, -6.0, 34, 16, "night", "Very high"),
        # Close calls
        "in_by_10": S("In by 10 cm", 3.04, 4.6, -7.0, 32, 17, "overcast", "Close calls"),
        "in_by_4": S("In by 4 cm", -3.10, 5.2, 6.5, 32, 17, "clear", "Close calls"),
        "clips_top_in": S("Clips the inside line", 3.20, _OVER + 0.5, -6.0, 32, 16, "day", "Close calls", "over the post, half of it inside"),
        "dead_over_left": S("Dead over the left post", -3.325, _OVER + 0.7, 6.0, 32, 16, "sunset", "Close calls"),
        "outer_edge": S("Overlaps the outer edge", 3.45, _OVER + 0.6, -5.0, 32, 16, "stadium", "Close calls", "only 6 cm still over the post"),
        "out_by_8": S("Wide by 8 cm", 3.59, _OVER + 0.7, -5.0, 32, 16, "clear", "Close calls"),
        "out_by_25": S("Wide by 25 cm", -3.76, 7.2, 7.8, 33, 17, "overcast", "Close calls", "below the top, so the post hides it"),
        # Wides
        "wide_metre": S("Wide by a metre", -4.5, 10.5, 2.0, 33, 17, "sunset", "Wides"),
        "wide_drift": S("Drifts wide", 4.2, 9.6, -12.0, 30, 17, "stadium", "Wides", "from the far wing, across the goal"),
        # Off the woodwork and short
        "hits_post_back": S("Off the post, back out", 3.31, 4.4, -2.0, 32, 18, "day", "Woodwork and short", "comes back into play"),
        "hits_post_in": S("In off the post", 3.215, 4.8, -9.0, 30, 18, "clear", "Woodwork and short", "hits the inside and goes over"),
        "falls_short": S("Falls short", 0.4, -6.0, 2.0, 27, 5.2, "overcast", "Woodwork and short", "drops out of the sky in front of goal"),
        # Trouble
        "birds": S("Birds in the way", 0.9, 4.8, -5.0, 33, 17, "day", "Distractions", birds=7),
        "only_birds": S("Only birds", 0, 4, 0, 30, 17, "overcast", "Distractions", "no ball at all", birds=6, no_ball=True),
        "windy": S("Shaking cameras", -1.8, 4.7, 5.0, 33, 17, "day", "Distractions", "posts rocking in the wind", wobble=2.2),
        "flicker": S("Flickering lights", 1.9, 5.0, -4.0, 33, 17, "night", "Distractions", flicker=0.10),
        # Past what the cameras can do
        "low_over_bar": S("Just over the bar", 0.2, 0.55, 3.0, 30, 17, "day", "Blind spots", "50 cm over the middle of the bar",
                          limit="Both cameras look up, so they can't see a ball this low in the middle."),
        "past_the_lens": S("Right past the lens", 2.95, 1.15, 2.0, 32, 31, "day", "Blind spots", "a metre from the right camera",
                           limit="Only the right camera sees it: it's below the left camera's view."),
        "one_camera": S("Low by the right post", 2.4, 1.7, -4.0, 32, 20, "clear", "Blind spots",
                        limit="Only the right camera sees it: it's below the left camera's view."),
        "bar_height_edge": S("Just inside the view", 0.0, 2.1, 1.0, 30, 17, "stadium", "Blind spots", "as low as both cameras can see"),
    }
    # The same two shots in every light, so only the light differs
    for look, L in LOOKS.items():
        out[f"light_{look}_point"] = S(f"Point: {L.title.lower()}", -1.2, 4.7, 5.0, 33, 17, look, "Same shot, every light", "2 m inside the left post")
        out[f"light_{look}_post"] = S(f"Over the post: {L.title.lower()}", 3.34, _OVER + 0.6, -5.0, 32, 16, look, "Same shot, every light", "over the top of the right post")
    # Picked at random before anyone saw how the code does on them, to keep the score honest
    for u in json.loads(Path(__file__).with_name("unseen_shots.json").read_text()):
        n = int(u.pop("id").split("_")[1])
        out[f"unseen_{n:02d}"] = S(f"Unseen {n}", **u, group="Unseen", about="picked at random, with drag and swerve")
    return out


TESTS = _tests()


@dataclass
class Flight:
    """The ball every 1/960 s, bouncing off whatever it meets."""

    t: np.ndarray           # seconds from the kick
    p: np.ndarray           # n × 3
    cross_t: float | None   # when the centre passes the line, if it does
    cross: np.ndarray | None
    aim_t: float            # when it would have passed with nothing in the way
    hits: list[str] = field(default_factory=list)

    def at(self, t: float) -> np.ndarray:
        return np.array([np.interp(t, self.t, self.p[:, k]) for k in range(3)])

    def call(self) -> str:
        if self.cross is None and "post" in self.hits:
            return "post"
        if self.cross is None or self.cross[2] < BAR_H:
            return "no_cross"
        x = abs(float(self.cross[0]))
        if x + BALL_R <= HALF:
            return "goal"
        return "wide" if x - BALL_R >= HALF + 2 * POST_R else "post"


def _air(shot: Shot, v: np.ndarray) -> np.ndarray:
    """What the air does to the ball's speed, m/s²."""
    return np.array([shot.curve, 0.0, 0.0]) - shot.drag * float(np.linalg.norm(v)) * v


def _aim(shot: Shot, v: np.ndarray, aim_t: float) -> tuple[np.ndarray, float]:
    """Correct the kick for the air, so the ball still crosses where it was aimed."""
    dt, goal = 1 / 480, np.array([shot.x, shot.height + LENS_H])
    for _ in range(40):
        p, u, t = np.array([shot.from_x, shot.from_y, BALL_R]), v.copy(), 0.0
        while p[1] > 0 and t < 8:
            u = u + (_air(shot, u) - (0.0, 0.0, G)) * dt
            p, t = p + u * dt, t + dt
        miss, aim_t = goal - p[[0, 2]], t
        v[[0, 2]] += 0.8 * miss / t
        if np.abs(miss).max() < 0.01:
            break
    return v, aim_t


def fly(shot: Shot, seconds: float = 8.0) -> Flight:
    aim_t = shot.from_y / shot.speed
    z_aim = shot.height + LENS_H
    v = np.array([(shot.x - shot.from_x) / aim_t, -shot.speed, (z_aim - BALL_R + 0.5 * G * aim_t**2) / aim_t])
    in_air = bool(shot.drag or shot.curve)
    if in_air:
        v, aim_t = _aim(shot, v, aim_t)
    p = np.array([shot.from_x, shot.from_y, BALL_R])
    dt = 1 / 960
    pts, hits = [p.copy()], []
    cross_t = cross = None
    for i in range(1, int(seconds / dt)):
        v[2] -= G * dt
        if in_air and not hits:
            v = v + _air(shot, v) * dt
        q = p + v * dt
        for s in (-1, 1):                               # uprights
            d = q[:2] - (s * POST_X, 0.0)
            gap = float(np.hypot(*d))
            if gap < POST_R + BALL_R and q[2] < POST_TOP:
                n = d / gap
                q[:2] = np.array([s * POST_X, 0.0]) + n * (POST_R + BALL_R)
                v[:2] -= 1.62 * min(float(v[:2] @ n), 0.0) * n
                hits.append("post")
        d = np.array([q[1], q[2] - BAR_H])              # crossbar
        gap = float(np.hypot(*d))
        if gap < 0.055 + BALL_R and abs(q[0]) < POST_X:
            n = d / gap
            q[1:] = np.array([0.0, BAR_H]) + n * (0.055 + BALL_R)
            v[1:] -= 1.6 * min(float(v[1:] @ n), 0.0) * n
            hits.append("bar")
        if q[1] < STOP_NET_Y + BALL_R and v[1] < 0 and q[2] < 12.9:   # net behind the goal
            q[1] = STOP_NET_Y + BALL_R
            v = np.array([v[0] * 0.15, 0.9, v[2] * 0.25])
        if q[2] < BALL_R and v[2] < 0:                  # ground
            q[2] = BALL_R
            v *= (0.7, 0.7, -0.5)
        if cross_t is None and p[1] > 0 >= q[1]:
            k = p[1] / (p[1] - q[1])
            cross_t, cross = (i - 1 + k) * dt, p + (q - p) * k
        p = q
        pts.append(p.copy())
    return Flight(np.arange(len(pts)) * dt, np.array(pts), cross_t, cross, aim_t, hits)


def app_xyz(p) -> list[float]:
    """Blender position → the app's X (right post), Y (above the cameras), Z (field)."""
    return [round(float(p[0]), 4), round(float(p[2]) - LENS_H, 4), round(float(p[1]), 4)]


def clip_times(shot: Shot, flight: Flight) -> np.ndarray:
    """Seconds since the kick for every frame of a test clip."""
    slow = 1.35 if shot.speed < 12 or shot.height > 12 else 1.0  # longer in shot
    n = round((LEAD_S * slow + TAIL_S * slow) * FPS)
    return flight.aim_t - LEAD_S * slow + np.arange(n) / FPS

