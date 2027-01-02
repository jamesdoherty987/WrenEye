# Demo clips

Bundled stereo pairs for offline Scorejury demos: four on a full-size GAA pitch (computer-generated) and three filmed indoors on the small test rig. Each folder is:

```
samples/demo_<name>/
  left.mp4
  right.mp4
  meta.json        # capture metadata
  expected.json    # prior call label (goal / no_cross / post / wide)
  plane.json       # optional: posts already marked
```

| Folder | Expected call | Source event |
|--------|---------------|--------------|
| `demo_pitch_point` | GOAL | rendered: 2.24 m inside the left post |
| `demo_pitch_point_2` | GOAL | rendered: 19 cm inside the right post |
| `demo_pitch_wide` | WIDE | rendered: outside the left post, above its top |
| `demo_pitch_post` | POST | rendered: straight over the top of the right post |
| `demo_goal` | GOAL | `event_20261206_194300_380` |
| `demo_goal_2` | GOAL | `event_20261206_200248_656` |
| `demo_post` | POST (off the right post) | `event_20261206_201800_612` |

## Run

```bash
python tools/run_demo.py --list
python tools/run_demo.py              # demo_pitch_point
python tools/run_demo.py goal
python tools/run_demo.py goal_2
python tools/run_demo.py post
```

Or Start → **Demo clip** (picker).

## The pitch clips

Made with Blender by `tools/render_pitch_demo.py`, not filmed. The cameras are where the app expects
them on a 6.5 m goal (5 cm behind the posts, looking up and across), in black and white at 60 fps like
the real ones. `meta.json` holds exactly where the ball crosses.

`"gaa_goal": true` in `meta.json` makes the app measure that clip on a full-size goal whatever the
settings say. In the web app the posts come ready marked; the Qt window uses the cameras' own marks, so
mark them there first.

```bash
pip install bpy opencv-python-headless                  # Blender, in its own environment
python tools/render_pitch_demo.py wide --again          # one clip again (needs ffmpeg)
python tools/render_pitch_demo.py wide --look night --still shot.png   # one picture, in another light
```

To make a new shot, add a line to `DEMOS` or `TESTS` in `tools/pitch_shots.py`.

## The pitch tests

`pitch_tests/<shot>/` holds 90 more made shots for the **Tests** page: the two goal cameras
(`left.mp4`, `right.mp4`), a video for people (`view.mp4`: the view from the pitch beside both cameras)
and `shot.json` with the true flight, picture by picture. `plane.json` has the posts marked, the same for
all of them, and `results/` a finished run. The same script makes any that are missing:

```bash
python tools/render_pitch_demo.py
```

## The calibration clips

`calibration/` is what **Settings → Lens calibration → Practise with sample clips** opens: a made board
held up to two cameras whose lenses bend the picture. `truth.json` holds the lenses they were made with,
so the app can say how close it came.

```bash
python tools/render_calibration.py                      # the board, both cameras
python tools/render_calibration.py --shots --out lens   # six of the test shots, through the same lenses
```

## The films

`tools/render_explainer.py --out film` renders the pictures for the "how it works" film, and
`node tools/film/make_film.js film how-it-works.mp4` adds the words and drawings.
`node tools/film/make_walkthrough.js set-up.mp4 http://127.0.0.1:8787` films the web app being set up, from
opening the clip to the first call. Run that against a copy of Scorejury, as it marks the posts and changes
the goal setting. Both need Playwright, ffmpeg and `npm install` in `web/`.

## Add another

Put `left.mp4`, `right.mp4`, `meta.json` and `expected.json` in `samples/demo_<call>/`
(copy the two JSON files from another demo and edit them).
