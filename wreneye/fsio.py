"""Small file helpers shared by everything that stores the operator's work as JSON."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def write_text_atomic(path: Path, text: str) -> None:
    """
    Replace `path` in one step, so a crash or a full disk leaves the old file
    rather than half of the new one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        if path.exists():
            os.chmod(tmp, path.stat().st_mode & 0o777)
        else:  # mkstemp makes private files; match what a plain write would give
            os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, data: Any) -> None:
    write_text_atomic(path, json.dumps(data, indent=2))


def set_aside_broken(path: Path) -> Path | None:
    """Move an unreadable file out of the way so the next save can't destroy it."""
    for n in range(1, 100):
        spare = path.with_name(f"{path.name}.broken{n}")
        if not spare.exists():
            try:
                path.rename(spare)
            except OSError:
                return None
            return spare
    return None


def is_inside(root: Path, target: Path) -> bool:
    """True when `target` (symlinks and .. resolved) is somewhere under `root`."""
    return target.resolve().is_relative_to(root.resolve())
