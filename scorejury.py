#!/usr/bin/env python3
"""
Scorejury — main entry point.

  python scorejury.py
  python scorejury.py --list
  python -m scorejury
"""

from __future__ import annotations

from scorejury.live import main

if __name__ == "__main__":
    raise SystemExit(main())
