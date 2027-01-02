"""
Scorejury web UI entry point.

    python -m scorejury.web
    python -m scorejury.web --gaa-goal          # full GAA goal
    python -m scorejury.web --port 8787
    python -m scorejury.web --port 8787 --force   # free the port first
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def _pids_listening_on_port(port: int) -> list[int]:
    """Return PIDs with a TCP LISTENING socket on port (Windows + best-effort)."""
    pids: set[int] = set()
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                ["netstat", "-ano"], text=True, errors="replace",
            )
        except (OSError, subprocess.CalledProcessError):
            return []
        needle = f":{int(port)}"
        for line in out.splitlines():
            if "LISTENING" not in line.upper():
                continue
            if needle not in line:
                continue
            # Only match local bind …:port in the local-address column
            parts = line.split()
            if len(parts) < 5:
                continue
            local = parts[1] if parts[0].upper().startswith("TCP") else parts[0]
            if not (local.endswith(needle) or local.endswith(f"]{needle}")):
                continue
            try:
                pids.add(int(parts[-1]))
            except ValueError:
                continue
        return sorted(pids)

    # POSIX
    try:
        out = subprocess.check_output(
            ["lsof", "-ti", f"tcp:{int(port)}", "-sTCP:LISTEN"],
            text=True, errors="replace",
        )
        for tok in out.split():
            try:
                pids.add(int(tok))
            except ValueError:
                continue
    except (OSError, subprocess.CalledProcessError):
        pass
    return sorted(pids)


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, int(port)))
            return True
        except OSError:
            return False


def _force_free_port(port: int) -> None:
    pids = _pids_listening_on_port(port)
    if not pids:
        print(f"  Port {port} busy but no LISTENING PID found — retry in a second")
        return
    for proc_id in pids:
        print(f"  Freeing port {port} — stopping PID {proc_id}")
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(proc_id), "/F"],
                check=False, capture_output=True,
            )
        else:
            subprocess.run(
                ["kill", "-9", str(proc_id)],
                check=False, capture_output=True,
            )


def _web_page_outdated() -> bool:
    """True when web/dist is missing or older than the code it is built from."""
    built = WEB_DIR / "dist" / "index.html"
    if not built.is_file():
        return True
    sources = [p for p in (WEB_DIR / "src").rglob("*") if p.is_file()]
    sources += [p for p in WEB_DIR.iterdir() if p.suffix in (".html", ".js", ".ts", ".json")]
    return max(p.stat().st_mtime for p in sources) > built.stat().st_mtime


def _build_web_page() -> None:
    """web/dist isn't in git, so after a pull it would still be the old page."""
    if not _web_page_outdated():
        return
    npm = shutil.which("npm")
    if npm is None:
        print("  ! The web page is out of date and npm isn't installed: new features won't show.")
        return
    print("  Web page is out of date, rebuilding…")
    steps = [["run", "build"]]
    if not (WEB_DIR / "node_modules").is_dir():
        steps.insert(0, ["install"])
    for step in steps:
        if subprocess.run([npm, *step], cwd=WEB_DIR, check=False).returncode != 0:
            print("  ! Rebuild failed (see above): the old page will be shown.")
            return


def _ask_for_camera() -> None:
    """
    macOS only lets a program ask for camera permission from its main thread, and
    the server opens cameras from others, so ask here the first time.
    """
    from scorejury import stereo_plane_calib as plane

    access = plane.mac_camera_access()
    if access == "ask":
        import cv2

        print("  macOS will ask to use the camera: click Allow.")
        cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION).release()
        access = plane.mac_camera_access()
    if access == "denied":
        print(f"  ! {plane.CAMERA_DENIED_HINT}\n    (Demos work without it.)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scorejury React UI server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--reload", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Kill whatever is already listening on --port, then start",
    )
    parser.add_argument(
        "--gaa-goal",
        action="store_true",
        help="Full GAA goal: 6.5 m wide, 7.5 cm radius posts",
    )
    args = parser.parse_args(argv)
    if args.gaa_goal:
        from scorejury.settings import force_gaa_goal

        force_gaa_goal()

    try:
        import uvicorn
    except ImportError:
        print(
            "Missing uvicorn/fastapi — run: pip install fastapi uvicorn[standard]",
            file=sys.stderr,
        )
        return 1

    if not _port_free(args.host, args.port):
        holders = _pids_listening_on_port(args.port)
        if args.force:
            _force_free_port(args.port)
            import time
            time.sleep(0.6)
            if not _port_free(args.host, args.port):
                print(
                    f"ERROR: port {args.port} still busy after --force "
                    f"(PIDs {holders or '?'}).",
                    file=sys.stderr,
                )
                return 1
        else:
            if holders:
                kill_hint = (
                    f"Stop-Process -Id {holders[0]} -Force"
                    if sys.platform == "win32"
                    else f"kill -9 {holders[0]}"
                )
                print(
                    f"ERROR: port {args.port} in use by PID {', '.join(map(str, holders))}.\n"
                    f"  Free it:  {kill_hint}\n"
                    f"  Or start: python -m scorejury.web --port {args.port} --force",
                    file=sys.stderr,
                )
            else:
                print(
                    f"ERROR: port {args.port} in use.\n"
                    f"  Or start: python -m scorejury.web --port {args.port} --force",
                    file=sys.stderr,
                )
            return 1

    if args.host in ("127.0.0.1", "localhost", "::1"):
        os.environ["SCOREJURY_LOCAL_ONLY"] = "1"
    _build_web_page()
    _ask_for_camera()
    print(f"  Scorejury web → http://{args.host}:{args.port}")
    print("  Dev UI: cd web && npm run dev  (proxies /api + /ws here)")
    uvicorn.run(
        "scorejury.web_api:app",
        host=args.host,
        port=args.port,
        reload=bool(args.reload),
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
