"""Download the main dataset from Roboflow Universe.

Dataset: "Fetal Brain Abnormalities Ultrasound", workspace hritwik-trivedi-gkgrv,
project fetal-brain-abnormalities-ultrasound, licence CC BY 4.0.

The API key is read from .env (ROBOFLOW_API_KEY) and never printed: everything this script
writes to the console passes through a filter that masks it. Run it in its own environment so
roboflow's pinned dependencies never change the training environment (PowerShell):

    $env:UV_PROJECT_ENVIRONMENT = ".venv-data"
    uv run --only-group data python scripts/download_data.py --list
    uv run --only-group data python scripts/download_data.py --version N

--list saves project and version metadata to data/raw/roboflow/metadata.json and prints a
summary. --version N downloads that version (COCO JSON for detection projects, class folders
for classification projects) to data/raw/roboflow/v<N>-<format>/.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = "hritwik-trivedi-gkgrv"
PROJECT = "fetal-brain-abnormalities-ultrasound"
OUT_DIR = REPO_ROOT / "data" / "raw" / "roboflow"


class RedactingStream(io.TextIOBase):
    """Text stream wrapper that masks a secret before anything reaches the console."""

    def __init__(self, stream: io.TextIOBase, secret: str) -> None:
        self._stream = stream
        self._secret = secret

    def write(self, s: str) -> int:
        self._stream.write(s.replace(self._secret, "***"))
        return len(s)

    def flush(self) -> None:
        self._stream.flush()


def load_key() -> str:
    from dotenv import dotenv_values

    key = (dotenv_values(REPO_ROOT / ".env").get("ROBOFLOW_API_KEY") or "").strip()
    if not key:
        raise SystemExit("ROBOFLOW_API_KEY is missing from .env (see .env.example).")
    return key


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [jsonable(v) for v in obj]
    if isinstance(obj, datetime | date):
        return obj.isoformat()
    if isinstance(obj, str | int | float | bool) or obj is None:
        return obj
    return str(obj)


def scrub(obj: Any, secret: str) -> Any:
    """Remove the secret from any string in a nested structure (belt and braces)."""
    if isinstance(obj, dict):
        return {k: scrub(v, secret) for k, v in obj.items() if "key" not in k.lower()}
    if isinstance(obj, list):
        return [scrub(v, secret) for v in obj]
    if isinstance(obj, str):
        return obj.replace(secret, "***")
    return obj


PROJECT_FIELDS = ["id", "name", "type", "created", "updated", "images", "unannotated",
                  "annotation", "classes", "splits", "multilabel", "public"]  # fmt: skip
VERSION_FIELDS = ["id", "version", "name", "created", "images", "splits", "preprocessing",
                  "augmentation", "exports", "type"]  # fmt: skip


def describe(project: Any) -> dict:
    meta = {f: jsonable(getattr(project, f, None)) for f in PROJECT_FIELDS}
    meta["versions"] = [
        {f: jsonable(getattr(v, f, None)) for f in VERSION_FIELDS} for v in project.versions()
    ]
    return meta


def print_summary(meta: dict) -> None:
    print(f"\nproject: {meta['name']} | type: {meta['type']} | images: {meta['images']}")
    print(f"annotation group: {meta['annotation']} | multilabel: {meta['multilabel']}")
    print(f"splits (project): {meta['splits']}")
    classes = meta.get("classes") or {}
    print(f"classes ({len(classes)}):")
    for name, count in sorted(classes.items(), key=lambda kv: -int(kv[1] or 0)):
        print(f"  {name}: {count}")
    print(f"\nversions ({len(meta['versions'])}):")
    for v in meta["versions"]:
        print(f"- version {v['version']} '{v['name']}' created {v['created']}")
        print(f"    images: {v['images']}  splits: {v['splits']}")
        print(f"    preprocessing: {json.dumps(v['preprocessing'])}")
        print(f"    augmentation:  {json.dumps(v['augmentation'])}")
        print(f"    exports: {v['exports']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the Roboflow fetal brain dataset.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--list", action="store_true", help="save and print project/version metadata"
    )
    group.add_argument("--version", type=int, help="download this dataset version")
    parser.add_argument(
        "--format", help="export format (default: coco for detection, folder for classification)"
    )
    args = parser.parse_args()

    key = load_key()
    sys.stdout = RedactingStream(sys.stdout, key)
    sys.stderr = RedactingStream(sys.stderr, key)

    from roboflow import Roboflow

    project = Roboflow(api_key=key).workspace(WORKSPACE).project(PROJECT)
    meta = scrub(describe(project), key)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print_summary(meta)
    if args.list:
        return

    fmt = args.format or ("folder" if meta["type"] == "classification" else "coco")
    dest = OUT_DIR / f"v{args.version}-{fmt}"
    print(f"\ndownloading version {args.version} as '{fmt}' to {dest}")
    project.version(args.version).download(fmt, location=str(dest), overwrite=False)
    print("done")


if __name__ == "__main__":
    main()
