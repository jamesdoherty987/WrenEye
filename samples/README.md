# Demo clips

Bundled stereo pairs for offline Wreneye demos. Each folder is:

```
samples/demo_<name>/
  left.mp4
  right.mp4
  meta.json        # capture metadata
  expected.json    # prior call label (goal / no_cross / post / wide)
```

| Folder | Expected call | Source event |
|--------|---------------|--------------|
| `demo_goal` | GOAL | `event_20261206_194300_380` |
| `demo_goal_2` | GOAL | `event_20261206_200248_656` |
| `demo_post` | POST (off the right post) | `event_20261206_201800_612` |

## Run

```bash
python tools/run_demo.py --list
python tools/run_demo.py              # demo_goal
python tools/run_demo.py goal_2
python tools/run_demo.py post
```

Or Start → **Demo clip** (picker).

## Add another

Put `left.mp4`, `right.mp4`, `meta.json` and `expected.json` in `samples/demo_<call>/`
(copy the two JSON files from another demo and edit them).
