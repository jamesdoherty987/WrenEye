"""
Calls on a referee's watch or phone. Off until someone turns it on in Settings.

The app itself only answers this computer, so this is a second, much smaller
server for the local network. It can be read and nothing else: no cameras, no
buttons, no clips. Every request needs the six-digit code.

    GET /                                  the watch screen (referee_watch.html)
    GET /calls?code=123456&after=0&wait=5  the latest calls as JSON

`/calls` answers at once when something has changed since `after`, and otherwise
holds the request for up to `wait` seconds until it does. Plain requests rather
than a WebSocket, because every watch and phone can make them.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import socket
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from scorejury.fsio import write_json_atomic
from scorejury.web_errors import err
from scorejury.web_log import LOG

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STORE = PROJECT_ROOT / "exports" / "stereo" / "referee.json"
PAGE = Path(__file__).with_name("referee_watch.html")

HOST = "0.0.0.0"
PORTS = range(8788, 8798)  # the first free one
CALLS_KEPT = 10
MAX_WAIT_S = 25.0
GONE_AFTER_S = 4.0  # between two requests a device is still there
WRONG_CODES = 10  # per address and minute, then it has to wait

TITLES = {
    "goal": "Point",
    "wide": "Wide",
    "post": "Off the post",
    "no_cross": "Still in play",
    "no_call": "No call",
    "short": "Too short",
    "test": "Test",
}


def lan_addresses() -> list[str]:
    """This computer's addresses on its networks, the most likely one first."""
    found: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # sends nothing: only picks the route
            found.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        import psutil  # comes with ultralytics

        up = {name for name, st in psutil.net_if_stats().items() if st.isup}
        found += [
            a.address
            for name, addrs in psutil.net_if_addrs().items() if name in up
            for a in addrs if a.family == socket.AF_INET
        ]
    except (ImportError, OSError):
        try:
            found += socket.gethostbyname_ex(socket.gethostname())[2]
        except OSError:
            pass
    return [a for a in dict.fromkeys(found) if not a.startswith(("127.", "169.254.", "0."))]


def qr_png(text: str) -> bytes:
    code = cv2.QRCodeEncoder_create().encode(text)
    code = cv2.copyMakeBorder(code, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    code = cv2.resize(code, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    return np.asarray(cv2.imencode(".png", code)[1]).tobytes()


def _new_code() -> str:
    return f"{secrets.randbelow(1_000_000):06d}"


class RefereeFeed:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._switch = threading.Lock()
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self.port = 0
        # From the clock, so it keeps growing when the app restarts
        self._rev = int(time.time() * 1000)
        self._status = "paused"
        self._calls: deque[dict[str, Any]] = deque(maxlen=CALLS_KEPT)
        self._devices: dict[tuple[str, str], list[float]] = {}  # [open requests, last seen]
        self._wrong: dict[str, deque[float]] = {}
        try:
            saved = json.loads(STORE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        saved = saved if isinstance(saved, dict) else {}
        code = str(saved.get("code") or "")
        self.code = code if len(code) == 6 and code.isdecimal() else _new_code()
        self._wanted = saved.get("on") is True
        self.app = self._make_app()

    # —— on and off ——
    @property
    def on(self) -> bool:
        return self._server is not None

    def resume(self) -> None:
        """When the app starts: on again if it was on when it closed."""
        if self._wanted:
            try:
                self.start()
            except Exception as exc:  # noqa: BLE001 - the rest of the app must still start
                LOG.warn(f"Referee's watch stayed off: {exc}")

    def start(self) -> None:
        with self._switch:
            if self.on:
                return
            sock = self._open_socket()
            server = uvicorn.Server(uvicorn.Config(
                self.app, log_level="warning", access_log=False, lifespan="off",
                limit_concurrency=100, timeout_graceful_shutdown=1,
            ))
            thread = threading.Thread(
                target=server.run, kwargs={"sockets": [sock]}, name="scorejury-referee", daemon=True,
            )
            with self._lock:
                self._calls.clear()
                self._devices.clear()
                self.port = sock.getsockname()[1]
                self._server, self._thread = server, thread
                self._bump()
            thread.start()
            self._save(True)
        LOG.action(f"Referee's watch turned on, port {self.port}")

    def stop(self, *, remember: bool = True) -> None:
        """`remember=False` when the app closes, so it comes back on next time."""
        with self._switch:
            with self._lock:
                server, thread = self._server, self._thread
                self._server = self._thread = None
            if server is not None:
                server.should_exit = True
                if thread is not None:
                    thread.join(timeout=4)
                LOG.action("Referee's watch turned off")
            if remember:
                self._save(False)

    @staticmethod
    def _open_socket() -> socket.socket:
        for port in PORTS:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            if sys.platform != "win32":  # on Windows this would share a port in use
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((HOST, port))
                sock.listen(64)  # a watch may ask before the server's thread is up
                return sock
            except OSError:
                sock.close()
        raise err(
            "REFEREE_PORT", "Could not turn on the referee's watch",
            f"Ports {PORTS[0]} to {PORTS[-1]} are all in use on this computer.",
            hint="Close other copies of Scorejury and try again.", status=409,
        )

    def _save(self, on: bool) -> None:
        self._wanted = on
        try:
            write_json_atomic(STORE, {"on": on, "code": self.code})
        except OSError as exc:
            LOG.warn(f"Could not remember the referee's watch setting: {exc}")

    def new_code(self) -> None:
        """Devices with the old code stop getting calls."""
        with self._lock:
            self.code = _new_code()
            self._devices.clear()
            self._bump()
        self._save(self._wanted)
        LOG.action("New code for the referee's watch")

    # —— what the watch is told ——
    def _bump(self) -> None:
        self._rev += 1

    def publish(self, call: str, *, confidence: float = 0.0, practice: bool = False) -> None:
        with self._lock:
            if not self.on:
                return
            self._bump()
            self._calls.appendleft({
                "id": self._rev,
                "call": call,
                "title": TITLES.get(call, call.replace("_", " ").capitalize()),
                "confidence": round(confidence) or None,
                "practice": practice,
                "at": time.monotonic(),
            })

    def set_status(self, status: str) -> None:
        """watching | checking | paused | problem"""
        with self._lock:
            if status != self._status:
                self._status = status
                self._bump()

    def latest(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            return {
                "rev": self._rev,
                "status": self._status,
                # Ages, because a watch's clock needn't agree with this computer's
                "calls": [
                    {**{k: v for k, v in c.items() if k != "at"}, "age_s": round(now - c["at"], 1)}
                    for c in self._calls
                ],
            }

    # —— for the app ——
    def devices(self) -> int:
        """How many watches and phones are connected right now."""
        now = time.monotonic()
        with self._lock:
            for key, (waiting, seen) in list(self._devices.items()):
                if not waiting and now - seen > GONE_AFTER_S:
                    del self._devices[key]
            return len(self._devices)

    def summary(self) -> dict[str, Any]:
        return {"on": self.on, "devices": self.devices() if self.on else 0}

    def links(self) -> list[str]:
        return [f"http://{a}:{self.port}/?code={self.code}" for a in lan_addresses()]

    def info(self) -> dict[str, Any]:
        on = self.on
        return {
            **self.summary(),
            "code": self.code if on else "",
            "links": self.links() if on else [],
            "local_link": f"http://127.0.0.1:{self.port}/?code={self.code}" if on else "",
        }

    # —— the small server ——
    def _refuse(self, address: str, code: str) -> JSONResponse | None:
        """The answer for a request that may not read the calls, else None."""
        now = time.monotonic()
        with self._lock:
            wrong = self._wrong.get(address, deque())
            while wrong and now - wrong[0] > 60:
                wrong.popleft()
            if len(wrong) >= WRONG_CODES:
                return JSONResponse({"error": "Too many wrong codes. Wait a minute."}, 429)
            if secrets.compare_digest(code.encode(), self.code.encode()):
                self._wrong.pop(address, None)
                return None
            if len(self._wrong) > 1000:
                self._wrong.clear()
            wrong.append(now)
            self._wrong[address] = wrong
        return JSONResponse({"error": "Wrong code"}, 403)

    def _make_app(self) -> FastAPI:
        app = FastAPI(title="Scorejury calls", docs_url=None, redoc_url=None, openapi_url=None)

        @app.get("/")
        def page():
            return HTMLResponse(PAGE.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})

        @app.get("/calls")
        async def calls(request: Request, code: str = "", after: int = 0, wait: float = 0.0, device: str = ""):
            address = request.client.host if request.client else ""
            refused = self._refuse(address, code)
            if refused is not None:
                return refused
            end = time.monotonic() + min(max(wait, 0.0), MAX_WAIT_S)
            key = (address, device[:32])
            with self._lock:
                entry = self._devices.setdefault(key, [0, 0.0])
                entry[0] += 1
            try:
                while self._rev == after and time.monotonic() < end and self.on:
                    if await request.is_disconnected():
                        break
                    await asyncio.sleep(0.1)
            finally:
                with self._lock:
                    entry[0] -= 1
                    entry[1] = time.monotonic()
            if code != self.code:  # changed while this one waited
                return JSONResponse({"error": "Wrong code"}, 403)
            return JSONResponse(self.latest(), headers={"Cache-Control": "no-store"})

        return app
