# Scorejury

Final year project — stereo goal-line system for a football (sliotar later).
Arducam UC-844 USB cameras + YOLOv8, OpenCV. Runs on one laptop (Mac / Windows)
with both cameras plugged in by USB.

## Setup

Use **Python 3.11** (3.14 cannot install the pinned torch build).

```bash
git clone https://github.com/jamesdoherty987/WrenEye.git scorejury
cd scorejury
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Windows laptop with an NVIDIA card:** also run this, inside the same environment. The normal install leaves the card unused.

```bash
python -m pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

The app picks the fastest option it finds (NVIDIA, then Apple GPU, then processor) and prints `Running on …` when it starts. Check that line names your card.

Copy `models/football_yolov8n.pt` onto the machine if you already trained.

## Web UI (primary)

React operator console: **Watch** (cameras, demos, calls and replays), **Setup** (a four-step guide), **Clips** (review and label), **Tests** (made shots on a full-size goal, see below), **Train** (teach it the ball) and **Settings** (including lens calibration and the referee's watch). Press **?** in the app for the keyboard shortcuts.

```bash
# backend (API + WebSocket on :8787)
pip install -r requirements.txt
python -m scorejury.web

# frontend (dev — proxies to the API)
cd web
npm install
npm run dev
# open http://127.0.0.1:5173
```

Production: `python -m scorejury.web` also serves the built page, and rebuilds it first when the code in `web/` is newer (needs npm).

**Day-to-day testing:** Watch → **Demo clips** → pick a shot → **Make the call** → **Save clip** or **Close**.
Without a ball model in `models/`, the four pitch demos find the ball by its movement and make a real call. The indoor demos show their known answer and say so.

### Pitch tests

The **Tests** page holds 90 computer-made shots on a full-size goal: flat out past a camera, high over the posts, within centimetres of an upright, off the woodwork, birds, wind, flickering lights, and the same two shots in ten kinds of light. The last 32 were picked at random, with drag and swerve, before anyone saw how the app does on them. The true flight of each is known, so every run is scored: right calls, how far off the ball was at the line, and how far off in flight.

Press **Run all** to track and call them again, for instance after changing a setting or training a new model. Earlier runs stay in the list (`exports/stereo/pitch_runs/`), and a shot that a newer run fixed or broke is marked. Open a shot to see the tracking, the goal line and the crossing over the video, in 3D, and close up at the post. The same from a terminal:

```bash
python -m scorejury.pitch_tests                # every shot
python -m scorejury.pitch_tests fast birds     # shots with these words in their id
```

To see how the call does on shots nobody tuned it for, `python tools/flight_check.py` makes thousands of random flights, with drag, spin, bounces off the posts and gaps in the tracking, and scores them in about half a minute. It skips the pictures, so it tests the measuring and the call, not finding the ball. `--seed` gives other flights, `--marks 2` marks the posts 2 pixels off, as a tap by hand might.

With a trained model installed the runs use it. Without one they find the ball by its movement, which only suits clips like these.

Only the app's own page can use the API: requests from other websites are refused. On the default address it also refuses any host name but this computer's.

### Referee's watch

**Settings → Referee's watch → On** shows each call on a watch or phone as soon as it is made. It is off until you turn it on. The device needs a web browser and the same Wi-Fi as the laptop; at a pitch, a phone's hotspot does. Scan the QR code, or type the address and the six-digit code, then tap the screen once. **Send a test** checks it before a match, and the header shows how many devices are connected. If nothing opens, allow Python through the laptop's firewall.

This is a second small server (port 8788, or the next free one) that only gives out calls. The cameras, clips and buttons stay on the laptop. The connection isn't encrypted, so use a network you trust. **New code** cuts off every device with the old one.

A web page stops when the screen sleeps, so set the screen to stay on. An app made for one watch can buzz with the screen off, and would read the same calls:

```
GET http://<laptop>:8788/calls?code=123456&after=0&wait=5

{"rev": 1767221475001, "status": "watching",
 "calls": [{"id": 1767221475001, "call": "goal", "title": "Point",
            "confidence": 93, "practice": false, "age_s": 0.2}]}
```

Send the last `rev` back as `after`: the answer comes when something changes, or after `wait` seconds (25 at most). `calls` has the newest first, up to ten. `call` is `goal`, `wide`, `post`, `no_cross` (still in play), `no_call` (not seen well enough to say), `short` or `test`; `confidence` can be null; `practice` marks demos and tests. `status` is `watching`, `checking`, `paused` or `problem`. A wrong code gets 403, and ten in a minute get 429.

| Watch | What an app needs |
|---|---|
| Wear OS (Samsung, Pixel) | Can ask the laptop directly over Wi-Fi |
| Apple Watch | An iPhone app beside it that asks the laptop and passes calls on, as watch apps can't normally reach local addresses |
| Garmin | A phone app beside it too: plain `http` only works to the phone itself |

### Using the cameras

1. Plug both cameras into the laptop, each into its **own USB port**. Two on one hub can stall, as they share its speed.
2. `python -m scorejury.web`, then open http://127.0.0.1:8787. The first time on a Mac, click **Allow** when it asks to use the camera.
3. **Setup** walks through it: turn on the cameras, check left and right (**Swap left and right** if they're the wrong way round), turn the pictures, measure, mark the posts.
4. **Watch → My cameras → Start watching.** Movement starts a recording; when it's over the clip is checked and a replay opens if there was a shot (checking took about 7–11 s on an M2 Mac at 50 fps).
5. Close the replay and it carries on. It keeps watching while a clip is checked or replayed, and holds up to two more.

**Frame rate:** the number at the top right is what the cameras are really delivering. The web app asks for up to 60 (`record_fps` in `scorejury.toml`, 10–120). If it stays well below that, give each camera its own USB port and add light: in the dark a camera slows down to expose for longer. Plug the laptop into its charger, as many slow down on battery.

On a full-size goal the marks then move onto the edges of the posts by themselves, because a tap that is 2 pixels off puts the ball about 15 cm off at the line. Tap the two marks on a post as far apart as you can, and for the near post tap its inner edge. The cameras are taken to be behind the posts.

Mark the posts again whenever a camera moves, is swapped or is rotated (the app warns you about the last two). Each demo keeps its own marks in `exports/stereo/demo_planes/`, so practising never touches the real ones. Left and right are as seen standing behind the goal, facing the pitch.

**Lens calibration** (optional, once per camera): every lens bends the picture a little, and **Settings → Lens calibration** measures by how much. Print the board on A4, stick it to something flat, press **Take the pictures for me** and hold it up to each camera: a picture is taken whenever the board is still and somewhere new, so nobody has to stay at the laptop. The squares show which parts of the picture it has been in. Then press **Measure** (under 1 px of error is good) and mark the posts again. If you printed a board before December 2026, print it again: its title covered some of the markers. **Practise with sample clips** goes through all of it without a camera or a board, and saves nothing.

The laptop's own camera and phones are skipped when picking; on a Mac each camera is remembered by the USB port it's in.

**Replay drawing:** every Call replay (Qt and web) shows a to-scale plan, elevation and end view beside the video. Key **V** hides it. Faint red shows the cameras: position, line of sight (dotted) and field of view (shaded).
Ball radius is half `ball_diameter_m` (11 cm); post radius 1.5 cm, or 7.5 cm with `--gaa-goal` (also accepted by `python -m scorejury.web`).

**Close-up, 3D or Measured:** the close-up shows the ball and the nearer post at their real size, with the gap between them. A pale band around the ball is how far off the measurement may be. **Auto** speed slows right down as the ball reaches the line. The plan view has the field at the top.

**Point, post or wide:** a point needs the whole ball inside the posts. Wide needs the whole ball past the *outer* face of the post. Anything between is off the post.
A ball that hits a post and comes back out is off the post too.

**How the call is made** (`scorejury/flight_fit.py`): one flight, with gravity, drag, a little swerve and at most one bounce, is fitted to everything both cameras saw. The app then tries 400 flights within the doubt that's left. "Sure" is the share of them that agree with the call. When only one camera followed the ball, a call is made only if at least 97 in 100 agree. Otherwise it says **No call**, which isn't the same as "Still in play". The doubt counts the marks on the posts too, since they say where the cameras point: a mark that moved itself onto the post is taken to be good to half a pixel, a tap to a pixel and a half.

The Qt shell (`python scorejury.py`) remains available as a fallback.

## Qt app / CLI

### 1) Live cameras

```bash
python scorejury.py              # start screen → auto-finds two cameras
python scorejury.py --gaa-goal   # 6.5 m GAA posts, behind 5 cm
python scorejury.py --list
python scorejury.py --left 2 --right 1
python scorejury.py --fast
```

**IR / light (NOIR cams):** if a fast ball looks like a black smear, add a cheap IR flood (or more light) aimed at the goal mouth. Daylight usually needs none.

### 2) Offline video pair (no cameras)

```bash
python tools/run_demo.py --list     # four on a GAA pitch, three indoors
python tools/run_demo.py            # first sample (POINT, on the pitch)
python tools/run_demo.py goal_2     # second GOAL
python tools/run_demo.py post       # OFF THE POST
python tools/run_demo.py goal --gaa-goal   # treat the rig as a 6.5 m GAA goal
# or any pair:
python scorejury.py --video-left exports/stereo/pairs/pair_…_left.mp4 --video-right exports/stereo/pairs/pair_…_right.mp4
```

From the Start screen: **Demo clip** (picker). **Home** / Esc returns to Start (Q still quits). See `samples/README.md`.

### Config (`scorejury.toml`)

Edit **`scorejury.toml`** for rig geometry (`gaa_goal`, baseline, behind), FOV, YOLO, motion, etc. Alignment snaps save to `exports/stereo/plane.json`. CLI overrides toml.

Camera pick order: CLI → last saved pair → first two USB cameras.

**Capture:** `1280×800` full FOV (`[lens] capture_width/height`). VGA `640×480` is a center crop — only use it if USB stalls. Mark the posts again after changing size.

### Stereo geometry (do not “fix” in software)

World frame used by triangulation:

- **Posts / green mouth** at **Z = 0**
- **Cameras** at **Z = −behind** (a few cm behind the wood); if the post marks show they're in front of the goal, **+behind**
- Ball path for a shot: **+Z (field) → 0 (plane) → −Z (through)**

Mount cams **behind the goal**. In front also works: the side is read from the post marks. Do **not** add ad-hoc Z offsets (`+radius`, `z_plane=−behind`, etc.).

Align draws the green overlay with a convenience `behind=0` model so the posts don’t slide when you change lens offset — triangulation still uses the real camera poses.

### Flow

1. **Align** — guided 4-click far-post calibrate (auto-saves `exports/stereo/plane.json`)
2. **Play (event pipeline):**
   - **WATCH** — motion only + pre-roll buffer (no YOLO)
   - **CHECK** — YOLO only after motion
   - **REC** — record clip until ball leaves both cams
   - **Decide** — background thread → **GOAL / WIDE / NO GOAL** (plane crossing)
   - **RESULT / REPLAY** — GOAL/WIDE auto-replays; **Space** / Close ends replay

### Optional flags

| Flag | Role |
|------|------|
| `--imgsz` | YOLO input size |
| `--buffer-scale` | Downscale recorded frames |
| `--pre-roll` | Seconds kept before ball confirm |
| `--lost-s` | Both cams miss ball → end REC |

Calls auto-save under `exports/stereo/events/`. Keep a replay with **K** → `exports/stereo/saved/`.

## Layout

| Folder | Purpose |
|--------|---------|
| `scorejury/` | Product code — live app, event pipeline, stereo, web API |
| `web/` | React UI (Vite + TypeScript + Tailwind) |
| `tests/` | Automated tests |
| `tools/` | Technique tests & offline utilities |
| `training/` | Model training |
| `dataset/` | Images / videos / YOLO export |
| `models/` | Weights |
| `exports/` | Plane JSON, event clips, recordings, labels, ChArUco board |

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

`tests/test_decide.py` checks the Call against made-up shots with known answers; `tests/test_web.py` covers the web app, in temporary folders.

## Tools (optional)

```bash
python tools/record_video.py
python tools/review_video.py dataset/football/videos/football_000003.mp4
python tools/extract_frames.py
python tools/test_detect.py
python tools/run_demo.py        # bundled demos (also Start → Demo clip)
python tools/validate_shots.py  # known-shot Call check (samples/validation)
python tools/track_video.py dataset/football/videos/football_000003.mp4
python tools/stereo_record.py --left 0 --right 1
python tools/plane_overlay.py --left 0 --right 1
python training/train_football.py
```
