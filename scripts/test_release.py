"""Test a release zip the way Preethi will use it, on Windows, and record what was measured.

Extracts the zip into a new folder whose path contains spaces, then runs start.bat with PATH cut
down to the Windows system folders and no Python or uv variables, so nothing from the
development set-up can help. It times the first start (which installs Python and the packages)
and a second start, calls /api/health, analyses a demo sample, downloads its PDF report, runs
stop.bat and benchmark.bat, runs make_desktop_icon.bat with the shortcut sent to a test folder
(not the real desktop) and reads the shortcut back, and writes
reports/release_test_<online|offline>.json.

  uv run python scripts/test_release.py                      # dist/FetalScanCheck.zip
  uv run python scripts/test_release.py --offline            # the offline zip, internet blocked
  uv run python scripts/test_release.py --remove-uv          # also test the uv installer fallback

``--offline`` points HTTP(S)_PROXY at a closed local port, so any download attempt fails.
The first-start time depends on the internet connection and is only indicative.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
import urllib.request
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

from fetalscan.io_utils import write_json
from fetalscan.paths import CACHE_DIR, REPO_ROOT, REPORTS_DIR

SYSTEM_PATH = r"C:\Windows\System32;C:\Windows;C:\Windows\System32\Wbem;C:\Windows\System32\WindowsPowerShell\v1.0"
DROP_PREFIXES = ("UV_", "PYTHON", "VIRTUAL_ENV", "CONDA", "PIP_", "NODE", "NPM_")
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))
MB = 1024 * 1024  # as Windows Explorer and make_release.py count


def clean_env(port: int, offline: bool) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(DROP_PREFIXES)}
    env["PATH"] = SYSTEM_PATH
    env["FSC_PORT"] = str(port)
    env["FSC_NO_BROWSER"] = "1"
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(k, None)
    if offline:
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            env[k] = "http://127.0.0.1:9"  # nothing listens there: downloads fail
    return env


def run_bat(
    path: Path, env: dict[str, str], log: Path, timeout: float = 900
) -> tuple[int, float, str]:
    """Run a .bat file and return its exit code, duration and output.

    The output goes to a file, not a pipe: start.bat leaves the server running, and the server
    inherits the batch file's output handle, so a pipe would never reach its end.
    """
    start = time.perf_counter()
    with log.open("w", encoding="utf-8", errors="replace") as f:
        code = subprocess.run(
            ["cmd", "/c", str(path)],
            cwd=path.parent,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        ).returncode
    return code, time.perf_counter() - start, log.read_text(encoding="utf-8", errors="replace")


def read_shortcut(lnk: Path, app: Path) -> dict:
    """Check a shortcut made by make_desktop_icon.bat, read back through the Windows shell."""
    if not lnk.is_file():
        return {}
    script = (
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:FSC_LNK); "
        "@{target = $s.TargetPath; folder = $s.WorkingDirectory; icon = $s.IconLocation} "
        "| ConvertTo-Json -Compress"
    )
    done = subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        env={**os.environ, "FSC_LNK": str(lnk)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    info = json.loads(done.stdout)
    icon = Path(info["icon"].rsplit(",", 1)[0])
    return {
        "target_is_start_bat": Path(info["target"]) == app / "start.bat",
        "starts_in_app_folder": Path(info["folder"]) == app,
        "icon_is_app_icon": icon == app / "fetalscan.ico" and icon.is_file(),
    }


def power_source() -> str:
    """Mains or battery: on battery a laptop runs slower, so the timings depend on it."""
    done = subprocess.run(
        ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Battery).BatteryStatus"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    codes = {int(x) for x in done.stdout.split() if x.strip().isdigit()}
    if not codes:
        return "mains (no battery)"
    if codes & {1, 4, 5}:  # discharging, low, critical
        return "battery"
    if codes <= {2, 3, 6, 7, 8, 9}:  # on AC, fully charged or charging
        return "mains"
    return "unknown"


def get(url: str, timeout: float = 10) -> bytes:
    with DIRECT.open(url, timeout=timeout) as r:
        return r.read()


def post_file(url: str, path: Path, timeout: float = 60) -> dict:
    boundary = uuid.uuid4().hex
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode()
        + path.read_bytes()
        + f"\r\n--{boundary}--\r\n".encode()
    )
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    with DIRECT.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def logged_downloads_mb(setup_log: Path) -> dict:
    """Sum the downloads uv lists in logs/setup.log ("Downloading numpy (12.0MiB)").

    uv lists only the larger files, so the sum is a lower bound on what was downloaded.
    """
    sizes = {}
    if setup_log.is_file():
        for line in setup_log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"\s*Downloading (.+?) \(([\d.]+)(KiB|MiB|GiB)\)\s*$", line)
            if m:
                factor = {"KiB": 1 / 1024, "MiB": 1.0, "GiB": 1024.0}[m.group(3)]
                sizes[m.group(1)] = round(float(m.group(2)) * factor, 1)
    return {"files": sizes, "total_mb": round(sum(sizes.values()), 1)}


def folder_mb(path: Path) -> float:
    """Disk space of the files under path in MB as Windows shows it (1 MB = 1,048,576 bytes),
    counting hard-linked files once.

    uv hard-links the packages from its cache into .venv, so a plain sum counts them twice.
    """
    if not path.exists():
        return 0.0
    seen: set[tuple[int, int]] = set()
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            st = os.stat(f)
            if (st.st_dev, st.st_ino) not in seen:
                seen.add((st.st_dev, st.st_ino))
                total += st.st_size
    return round(total / MB, 1)


def main() -> None:
    if sys.platform != "win32":
        raise SystemExit("This test runs the Windows .bat files; run it on Windows.")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--offline", action="store_true", help="test the offline zip")
    parser.add_argument("--zip", type=Path, help="zip to test (default: from dist/)")
    parser.add_argument("--port", type=int, help="port (default 8010, offline 8011)")
    parser.add_argument("--remove-uv", action="store_true", help="delete tools/uv.exe first")
    args = parser.parse_args()
    name = "FetalScanCheck_offline.zip" if args.offline else "FetalScanCheck.zip"
    zip_path = (args.zip or REPO_ROOT / "dist" / name).resolve()
    port = args.port or (8011 if args.offline else 8010)
    kind = "offline" if args.offline else "online"

    base = CACHE_DIR / "release test" / f"{kind} run {datetime.now():%H%M%S}"
    base.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(base)
    app = base / "FetalScanCheck"
    extracted_mb = folder_mb(app)
    if args.remove_uv:
        (app / "tools" / "uv.exe").unlink()
    env = clean_env(port, args.offline)
    out: dict = {
        "produced_by": "scripts/test_release.py" + (" --offline" if args.offline else ""),
        "date": datetime.now().isoformat(timespec="seconds"),
        "zip": zip_path.name,
        "zip_mb": round(zip_path.stat().st_size / MB, 1),
        "folder": str(app),
        "path_has_spaces": " " in str(app),
        "path_env": SYSTEM_PATH,
        "internet_blocked": args.offline,
        "uv_removed_before_start": args.remove_uv,
        "computer": f"{platform.platform()}, {platform.processor()}, {os.cpu_count()} logical CPUs",
        "extracted_mb": extracted_mb,
        "mb_unit": "1 MB = 1,048,576 bytes",
        "power": power_source(),
    }
    base_url = f"http://127.0.0.1:{port}"
    try:
        code, secs, log = run_bat(app / "start.bat", env, base / "start-1.log")
        out["first_start"] = {"exit_code": code, "seconds": round(secs, 1)}
        print(log)
        out["first_start"]["downloads_listed_by_uv"] = logged_downloads_mb(
            app / "logs" / "setup.log"
        )
        health = json.loads(get(f"{base_url}/api/health"))
        out["health"] = {
            k: health.get(k) for k in ("status", "model_version", "referral_threshold")
        }
        sample = sorted((app / "samples").glob("test-scan-*"))[0]
        t0 = time.perf_counter()
        pred = post_file(f"{base_url}/api/predict", sample)
        out["predict"] = {
            "file": sample.name,
            "accepted": pred.get("accepted"),
            "suggestion": (pred.get("top3") or [{}])[0].get("display_name"),
            "seconds": round(time.perf_counter() - t0, 2),
        }
        out["report_pdf_bytes"] = len(get(f"{base_url}/api/report/{pred['id']}"))
        out["uv_present_after_start"] = (app / "tools" / "uv.exe").is_file()
        code, secs, _ = run_bat(app / "stop.bat", env, base / "stop-1.log", timeout=60)
        try:
            get(f"{base_url}/api/health", timeout=2)
            down = False
        except OSError:
            down = True
        out["stop"] = {"exit_code": code, "server_down_after": down}
        code, secs, log = run_bat(app / "start.bat", env, base / "start-2.log")
        out["second_start"] = {"exit_code": code, "seconds": round(secs, 1)}
        run_bat(app / "stop.bat", env, base / "stop-2.log", timeout=60)
        code, secs, _ = run_bat(app / "benchmark.bat", env, base / "benchmark.log", timeout=300)
        bench = app / "logs" / "benchmark.txt"
        out["benchmark"] = {
            "exit_code": code,
            "text": bench.read_text(encoding="utf-8") if bench.is_file() else "",
        }
        shortcut_dir = base / "desktop for the shortcut test"
        shortcut_dir.mkdir()
        icon_env = {**env, "FSC_SHORTCUT_DIR": str(shortcut_dir)}
        code, _, _ = run_bat(
            app / "make_desktop_icon.bat", icon_env, base / "desktop-icon.log", timeout=60
        )
        lnk = shortcut_dir / "FetalScan Check.lnk"
        out["desktop_icon"] = {
            "exit_code": code,
            "created": lnk.is_file(),
            **read_shortcut(lnk, app),
        }
        out["installed_mb"] = {
            "note": "hard-linked files counted once; each part counted on its own",
            "total": folder_mb(app),
            "python": folder_mb(app / "python"),
            "venv": folder_mb(app / ".venv"),
            "uv_cache": folder_mb(app / ".uv-cache"),
        }
        out["power_at_end"] = power_source()
    finally:
        run_bat(app / "stop.bat", env, base / "stop-final.log", timeout=60)
    path = REPORTS_DIR / f"release_test_{kind}{'_uv_fallback' if args.remove_uv else ''}.json"
    write_json(path, out)
    print(json.dumps({k: v for k, v in out.items() if k != "benchmark"}, indent=1))
    print(out["benchmark"]["text"])
    print("wrote", path)


if __name__ == "__main__":
    main()
