"""Ring-buffer activity log shared by the web API and WebSocket clients."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


@dataclass
class LogEntry:
    id: str
    t: float
    level: str  # info | action | warn | error
    message: str
    hint: str = ""
    code: str = ""
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ActivityLog:
    def __init__(self, capacity: int = 200) -> None:
        self._buf: deque[LogEntry] = deque(maxlen=max(50, capacity))
        self._lock = threading.Lock()
        self._seq = 0
        self._listeners: list[Callable[[LogEntry], None]] = []

    def subscribe(self, fn: Callable[[LogEntry], None]) -> Callable[[], None]:
        with self._lock:
            self._listeners.append(fn)

        def _unsub() -> None:
            with self._lock:
                if fn in self._listeners:
                    self._listeners.remove(fn)

        return _unsub

    def emit(
        self,
        level: str,
        message: str,
        *,
        hint: str = "",
        code: str = "",
        detail: str = "",
    ) -> LogEntry:
        with self._lock:
            self._seq += 1
            entry = LogEntry(
                id=f"L{self._seq:05d}",
                t=time.time(),
                level=level,
                message=message,
                hint=hint,
                code=code,
                detail=detail,
            )
            self._buf.append(entry)
            listeners = list(self._listeners)
        for fn in listeners:
            try:
                fn(entry)
            except Exception:  # noqa: BLE001
                pass
        return entry

    def info(self, message: str, **kw: Any) -> LogEntry:
        return self.emit("info", message, **kw)

    def action(self, message: str, **kw: Any) -> LogEntry:
        return self.emit("action", message, **kw)

    def warn(self, message: str, **kw: Any) -> LogEntry:
        return self.emit("warn", message, **kw)

    def error(self, message: str, **kw: Any) -> LogEntry:
        return self.emit("error", message, **kw)

    def list(self, *, level: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._buf)
        if level and level != "all":
            items = [e for e in items if e.level == level]
        return [e.to_dict() for e in items[-limit:]]

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()


LOG = ActivityLog()
