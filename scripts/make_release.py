"""Build the Windows packages for running FetalScan Check on an ordinary laptop.

dist/FetalScanCheck.zip          downloads Python 3.12 and the runtime packages on first start
dist/FetalScanCheck_offline.zip  the same plus a wheelhouse and Python itself: no internet needed
dist/FetalScanCheck_source.zip   the committed project files at HEAD (git archive): code, docs,
                                 results and charts, without data, dataset images or model weights

The app zips contain start.bat / stop.bat / benchmark.bat / make_desktop_icon.bat (with
fetalscan.ico) / README_RUN.txt / DEMO_SCRIPT.pdf, the runtime code (no PyTorch), the built web
interface, the released ONNX models with their JSON settings, the report JSON files the
"Model performance" page reads, the demo samples (CC BY 4.0, with attribution) and uv.exe.

Needs: models/release/ (scripts/export_onnx.py, calibrate.py, choose_threshold.py), the built UI
(cd app/frontend && npm run build), the reports and docs/demo_script.pdf
(scripts/make_demo_script.py). Usage:

    uv run python scripts/make_release.py [--no-offline]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

from fetalscan import __version__
from fetalscan.io_utils import read_json, write_json, write_text
from fetalscan.paths import REPO_ROOT

DIST = REPO_ROOT / "dist"
NAME = "FetalScanCheck"
RELEASE_MODELS = REPO_ROOT / "models" / "release"
DEMO_SCRIPT = REPO_ROOT / "docs" / "demo_script.pdf"
MODEL_FILES = ["classifier.onnx", "classifier.json", "plane_check.onnx", "plane_check.json"]
# The app runs without the plane-type model; it is shipped when it has been exported.
OPTIONAL_MODEL_FILES = ["plane_type.onnx", "plane_type.json"]
BACKEND_FILES = [
    "__init__.py",
    "api.py",
    "audit.py",
    "benchmark.py",
    "main.py",
    "report_pdf.py",
    "serve.py",
    "service.py",
    "settings.py",
]
RUNTIME_MODULES = [  # everything app.backend imports from fetalscan (checked by a test)
    "__init__.py",
    "cam.py",
    "inference.py",
    "io_utils.py",
    "metrics.py",
    "paths.py",
    "preprocess.py",
    "referral.py",
]
REPORTS = [
    "test_metrics.json",
    "val_comparison.json",
    "selection.json",
    "calibration.json",
    "referral_threshold.json",
    "plane_check_val.json",
    "latency_candidates.json",
    "data_summary.json",
    "plane_check_data_summary.json",
    "plane_type_val.json",
    "plane_type_test.json",
]
UV_NOTE = """uv.exe is uv by Astral Software Inc., https://github.com/astral-sh/uv
It is dual-licensed under the MIT licence and the Apache License 2.0; see
https://github.com/astral-sh/uv/blob/main/LICENSE-MIT and
https://github.com/astral-sh/uv/blob/main/LICENSE-APACHE
FetalScan Check uses it only to install Python and the runtime packages into this folder.
"""
SOURCE_NOTE = r"""FetalScan Check - source code
=============================

This is the source code of the project "Deep Learning Based Fetal Abnormality Detection Using
Ultrasound", version {version} (commit {commit}). It holds the code, the documents, the
measured results and the charts. It does not hold the datasets, any dataset images or the
trained model files: they are large, and the code can be read without them.

To run the app, use FetalScanCheck.zip or FetalScanCheck_offline.zip instead.

Where to look
  README.md                     what the project does, how it was built, and every result
  docs\                         results, model card, dataset card, demo script, progress log
  src\fetalscan\                preprocessing, training, calibration, heatmaps, the pipeline
  app\backend\, app\frontend\   the web app (FastAPI and React)
  scripts\                      the scripts that produced every number in docs and reports
  tests\                        automated tests (synthetic images only)

To read it comfortably, open this folder in Visual Studio Code (File > Open Folder).
"""


def run(cmd: list[str], **kw) -> str:
    print("  $", " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout


def find_uv() -> Path:
    found = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv.exe")
    path = Path(found)
    if not path.is_file():
        sys.exit("uv.exe not found; install uv first")
    return path


def uv_version(uv: Path) -> str:
    out = run([str(uv), "--version"]).split()  # "uv 0.14.0 (hash date target)"
    return out[1]


def python_version() -> str:
    return ".".join(map(str, sys.version_info[:3]))


def managed_python(uv: Path, version: str) -> Path:
    entries = json.loads(
        run([str(uv), "python", "list", "--only-installed", "--output-format", "json"])
    )
    for e in entries:
        path = Path(e["path"])
        root = path.parent
        if (
            e["version"] == version
            and e["implementation"] == "cpython"
            and root.name == e["key"]  # a real managed install folder, not a shim
            and (root / "python.exe").is_file()
        ):
            return root
    sys.exit(f"No uv-managed CPython {version} found (run: uv python install {version})")


def shipped_model_files() -> list[str]:
    optional = [f for f in OPTIONAL_MODEL_FILES if (RELEASE_MODELS / f).is_file()]
    return MODEL_FILES + (optional if len(optional) == len(OPTIONAL_MODEL_FILES) else [])


def check_inputs(allow_uncalibrated: bool) -> dict:
    missing = [f for f in MODEL_FILES if not (RELEASE_MODELS / f).is_file()]
    if missing:
        sys.exit(f"models/release is missing {missing}; run export_onnx.py first")
    if len(shipped_model_files()) == len(MODEL_FILES):
        print("note: no plane-type model (scripts/export_plane_type.py); shipping without it")
    meta = read_json(RELEASE_MODELS / "classifier.json")
    if not (meta.get("calibrated") and meta.get("threshold_chosen")) and not allow_uncalibrated:
        sys.exit("classifier.json is not calibrated or has no referral threshold yet")
    static = REPO_ROOT / "app" / "backend" / "static" / "index.html"
    if not static.is_file():
        sys.exit("The web interface is not built: cd app/frontend && npm run build")
    for name in shipped_model_files():
        if name.endswith(".onnx"):
            j = read_json(RELEASE_MODELS / name.replace(".onnx", ".json"))
            digest = hashlib.sha256((RELEASE_MODELS / name).read_bytes()).hexdigest()
            if j.get("onnx_sha256") and j["onnx_sha256"] != digest:
                sys.exit(f"{name} does not match the checksum in its JSON")
    return meta


def stage(target: Path, uv: Path, meta: dict) -> None:
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    win = REPO_ROOT / "packaging" / "windows"
    version = python_version()
    uv_ver = uv_version(uv)
    for name in [
        "start.bat",
        "stop.bat",
        "benchmark.bat",
        "make_desktop_icon.bat",
        "README_RUN.txt",
    ]:
        data = (win / name).read_bytes().replace(b"@PYTHON_VERSION@", version.encode())
        data = data.replace(b"@UV_VERSION@", uv_ver.encode())
        data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")  # CRLF for Windows tools
        (target / name).write_bytes(data)
    shutil.copy2(win / "fetalscan.ico", target / "fetalscan.ico")
    shutil.copy2(DEMO_SCRIPT, target / "DEMO_SCRIPT.pdf")

    (target / "app" / "backend").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "app" / "__init__.py", target / "app" / "__init__.py")
    for name in BACKEND_FILES:
        shutil.copy2(REPO_ROOT / "app" / "backend" / name, target / "app" / "backend" / name)
    shutil.copytree(REPO_ROOT / "app" / "backend" / "static", target / "app" / "backend" / "static")

    (target / "fetalscan").mkdir()
    for name in RUNTIME_MODULES:
        shutil.copy2(REPO_ROOT / "src" / "fetalscan" / name, target / "fetalscan" / name)

    (target / "models").mkdir()
    for name in shipped_model_files():
        shutil.copy2(RELEASE_MODELS / name, target / "models" / name)

    (target / "reports").mkdir()
    included = []
    for name in REPORTS:
        if (REPO_ROOT / "reports" / name).is_file():
            shutil.copy2(REPO_ROOT / "reports" / name, target / "reports" / name)
            included.append(name)

    samples = REPO_ROOT / "samples"
    if (samples / "samples.json").is_file():
        shutil.copytree(samples, target / "samples")

    (target / "tools").mkdir()
    shutil.copy2(uv, target / "tools" / "uv.exe")
    write_text(target / "tools" / "UV_LICENCE.txt", UV_NOTE)

    export = ["export", "--only-group", "runtime", "--no-emit-project", "--frozen"]
    req = run([str(uv), *export, "--format", "requirements.txt"], cwd=REPO_ROOT)
    write_text(target / "requirements-runtime.txt", req)

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True
        ).stdout.strip()
    )
    write_json(
        target / "release.json",
        {
            "produced_by": "scripts/make_release.py",
            "built": datetime.now().isoformat(timespec="seconds"),
            "app_version": __version__,
            "model_version": meta["model_version"],
            "plane_check_version": read_json(RELEASE_MODELS / "plane_check.json")["model_version"],
            "plane_type_version": (
                read_json(RELEASE_MODELS / "plane_type.json")["model_version"]
                if "plane_type.json" in shipped_model_files()
                else None
            ),
            "python": version,
            "git_commit": commit,
            "git_dirty": dirty,
            "reports": included,
        },
    )


def add_offline(target: Path, uv: Path) -> None:
    wheels = target / "wheelhouse"
    wheels.mkdir()
    pip = [str(uv), "tool", "run", "--from", "pip", "pip", "download", "--quiet"]
    where = ["-r", str(target / "requirements-runtime.txt"), "-d", str(wheels)]
    platform = ["--only-binary=:all:", "--platform", "win_amd64", "--python-version", "3.12"]
    run([*pip, *where, *platform, "--implementation", "cp", "--abi", "cp312"], cwd=REPO_ROOT)
    py = managed_python(uv, python_version())
    shutil.copytree(py, target / "python" / py.name, ignore=shutil.ignore_patterns("__pycache__"))


def make_source_zip(zip_path: Path) -> None:
    """The committed files at HEAD, so the copy matches a commit exactly."""
    if zip_path.exists():
        zip_path.unlink()
    prefix = "fetal-abnormality-detection/"
    run(
        ["git", "archive", "--format=zip", f"--prefix={prefix}", "-o", str(zip_path), "HEAD"],
        cwd=REPO_ROOT,
    )
    commit = run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT).strip()
    note = SOURCE_NOTE.format(version=__version__, commit=commit).replace("\n", "\r\n")
    with zipfile.ZipFile(zip_path, "a", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr(prefix + "ABOUT_THIS_COPY.txt", note)


def make_zip(folder: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                z.write(path, Path(NAME) / path.relative_to(folder))


def main() -> None:
    global RELEASE_MODELS, DIST
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-offline", action="store_true")
    ap.add_argument("--allow-uncalibrated", action="store_true", help="for testing the scripts")
    ap.add_argument(
        "--model-dir", type=Path, default=RELEASE_MODELS, help="for testing the scripts"
    )
    ap.add_argument("--out", type=Path, default=DIST, help="output folder")
    args = ap.parse_args()
    RELEASE_MODELS, DIST = args.model_dir.resolve(), args.out.resolve()
    meta = check_inputs(args.allow_uncalibrated)
    if not DEMO_SCRIPT.is_file():
        sys.exit("docs/demo_script.pdf is missing; run scripts/make_demo_script.py first")
    uv = find_uv()
    DIST.mkdir(exist_ok=True)

    online = DIST / NAME
    print(f"Staging {online}")
    stage(online, uv, meta)
    make_zip(online, DIST / f"{NAME}.zip")
    sizes = {f"{NAME}.zip": (DIST / f"{NAME}.zip").stat().st_size}

    if not args.no_offline:
        offline = DIST / f"{NAME}_offline"
        print(f"Staging {offline}")
        if offline.exists():
            shutil.rmtree(offline)
        shutil.copytree(online, offline)
        add_offline(offline, uv)
        make_zip(offline, DIST / f"{NAME}_offline.zip")
        sizes[f"{NAME}_offline.zip"] = (DIST / f"{NAME}_offline.zip").stat().st_size

    make_source_zip(DIST / f"{NAME}_source.zip")
    sizes[f"{NAME}_source.zip"] = (DIST / f"{NAME}_source.zip").stat().st_size

    for name, size in sizes.items():
        print(f"{name}: {size / 2**20:.1f} MB")
    write_json(
        DIST / "release_sizes.json", {"produced_by": "scripts/make_release.py", "bytes": sizes}
    )


if __name__ == "__main__":
    main()
