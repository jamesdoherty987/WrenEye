#!/usr/bin/env python3
"""One-time checkerboard calibration for Scorejury cameras."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scorejury.lens_calib import main

if __name__ == "__main__":
    raise SystemExit(main())
