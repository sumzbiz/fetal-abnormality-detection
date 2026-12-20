"""Start, check and stop the local server (used by start.bat and stop.bat in the Windows package).

python -m app.backend.serve              run the server on 127.0.0.1 (blocks)
python -m app.backend.serve --running    exit 0 if FetalScan Check already answers on the port
python -m app.backend.serve --port-free  exit 0 if nothing is listening on the port
python -m app.backend.serve --wait 120   wait until the server answers (exit 1 on timeout)
python -m app.backend.serve --stop       stop the server that answers on the port
python -m app.backend.serve --check-runtime  exit 0 if the compiled packages load; else explain

Stopping asks the running server for its process id through /api/health, so only the process
that is really serving FetalScan Check is ended, never an unrelated one.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import signal
import socket
import sys
import time
import urllib.request
from pathlib import Path

HOST = "127.0.0.1"
ROOT = Path(__file__).resolve().parents[2]


def _port() -> int:
    return int(os.environ.get("FSC_PORT", "8000"))


# Never send local checks through a proxy: urllib otherwise uses HTTP_PROXY and the Windows proxy
# settings even for 127.0.0.1, which breaks start.bat on networks with a proxy.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _health(port: int, timeout: float = 2.0) -> dict | None:
    try:
        with _DIRECT.open(f"http://{HOST}:{port}/api/health", timeout=timeout) as r:
            body = json.loads(r.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    return body if isinstance(body, dict) and "status" in body else None


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((HOST, port)) != 0


def run(port: int) -> None:
    import uvicorn

    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    config = uvicorn.config.LOGGING_CONFIG
    config = json.loads(json.dumps(config))  # deep copy
    config["handlers"]["file"] = {
        "class": "logging.FileHandler",
        "filename": str(logs / "server.log"),
        "formatter": "default",
        "encoding": "utf-8",
    }
    for name in ("uvicorn", "uvicorn.error"):
        config["loggers"].setdefault(name, {"level": "INFO"})
        config["loggers"][name]["handlers"] = ["default", "file"]
    logging.getLogger("uvicorn.error").info("FetalScan Check starting on http://%s:%d", HOST, port)
    print(f"FetalScan Check is running at http://{HOST}:{port}  (close this window to stop it)")
    uvicorn.run(
        "app.backend.main:app",
        host=HOST,
        port=port,
        log_config=config,
        log_level="warning",
        access_log=False,
    )


def stop(port: int) -> int:
    health = _health(port)
    if health is None:
        print("FetalScan Check is not running.")
        return 0
    pid = health.get("pid")
    if not isinstance(pid, int):
        print("The server did not report its process id; close its window instead.")
        return 1
    with contextlib.suppress(OSError):
        os.kill(pid, signal.SIGTERM)  # TerminateProcess on Windows
    for _ in range(20):
        if _health(port, timeout=0.5) is None:
            print("FetalScan Check has stopped.")
            return 0
        time.sleep(0.25)
    print("The server is still answering; close its window instead.")
    return 1


VC_REDIST_URL = "https://aka.ms/vc14/vc_redist.x64.exe"


def check_runtime() -> int:
    """Return 0 if the compiled packages load. Otherwise print the likely fix and return 3.

    ONNX Runtime needs msvcp140.dll from the Microsoft Visual C++ Redistributable, which the
    package does not bundle. Most Windows computers have it; on one that does not, the server
    would fail on start, so start.bat runs this first and shows a plain message instead.
    """
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
        import PIL.Image  # noqa: F401
    except ImportError as exc:
        if sys.platform == "win32" and "DLL load failed" in str(exc):
            print(
                "  This computer is missing the Microsoft Visual C++ Redistributable (x64),\n"
                "  which ONNX Runtime needs. Download and install it from Microsoft:\n"
                f"    {VC_REDIST_URL}\n"
                "  then run start.bat again. (Installing it needs administrator rights.)"
            )
        else:
            print(f"  A required package could not be loaded: {exc}\n  See logs\\setup.log.")
        return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--running", action="store_true")
    group.add_argument("--port-free", action="store_true")
    group.add_argument("--wait", type=float, metavar="SECONDS")
    group.add_argument("--stop", action="store_true")
    group.add_argument("--check-runtime", action="store_true")
    args = ap.parse_args(argv)
    if args.check_runtime:
        return check_runtime()
    port = _port()
    if args.running:
        return 0 if _health(port) is not None else 1
    if args.port_free:
        return 0 if _port_free(port) else 1
    if args.wait is not None:
        deadline = time.monotonic() + args.wait
        while time.monotonic() < deadline:
            if _health(port) is not None:
                return 0
            time.sleep(0.5)
        return 1
    if args.stop:
        return stop(port)
    run(port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
