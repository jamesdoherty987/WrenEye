#!/usr/bin/env python3
"""Technique test: converging stereo calibration / projection check."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scorejury.stereo_calibrate import main

if __name__ == "__main__":
    raise SystemExit(main())
