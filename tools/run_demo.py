#!/usr/bin/env python3
"""
Run Scorejury on a bundled demo under samples/demo_*/.

  python tools/run_demo.py                 # first demo (demo_pitch_point)
  python tools/run_demo.py goal_2          # samples/demo_goal_2
  python tools/run_demo.py demo_post       # full folder name
  python tools/run_demo.py goal --gaa-goal # draw / measure as a full GAA goal
  python tools/run_demo.py --list

Or Start → Demo clip (picker when several exist).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scorejury.demo_clip import get_demo, list_demos
from scorejury.live import main as scorejury_main


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a bundled Scorejury demo clip")
    parser.add_argument(
        "name",
        nargs="?",
        default=None,
        help="Demo folder name or short id (goal, goal_2, post)",
    )
    parser.add_argument("--list", action="store_true", help="List available demos")
    parser.add_argument(
        "--gaa-goal", action="store_true",
        help="6.5 m GAA goal with 7.5 cm radius posts (default: compact, 1.5 cm)",
    )
    args = parser.parse_args()

    demos = list_demos()
    if args.list or (args.name is None and not demos):
        if not demos:
            print("No demos found under samples/demo_*/", file=sys.stderr)
            return 1
        print("Bundled demos:")
        for d in demos:
            print(f"  {d.label()}")
            print(f"    {d.left}")
            print(f"    {d.right}")
        if args.list:
            return 0

    demo = get_demo(args.name)
    if demo is None:
        print(f"ERROR: demo not found: {args.name!r}", file=sys.stderr)
        print("  Try: python tools/run_demo.py --list", file=sys.stderr)
        return 1

    print(f"Demo: {demo.label()}")
    print(f"  L = {demo.left}")
    print(f"  R = {demo.right}")
    sys.argv = [
        str(ROOT / "scorejury.py"),
        "--video-left",
        str(demo.left),
        "--video-right",
        str(demo.right),
    ]
    if args.gaa_goal or demo.gaa_goal:
        sys.argv.append("--gaa-goal")
    return int(scorejury_main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
