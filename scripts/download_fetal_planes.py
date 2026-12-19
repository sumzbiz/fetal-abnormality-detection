"""Download and extract FETAL_PLANES_DB (used only for the plane-check model).

Source: Zenodo record 3904280, DOI 10.5281/zenodo.3904280, licence CC BY 4.0.
Burgos-Artizzu, X.P. et al. (2020) "Evaluation of deep convolutional neural networks for
automatic classification of common maternal fetal ultrasound planes", Sci Rep 10, 10200.

The zip (2,088,522,169 bytes) is saved to data/raw/fetal_planes_db/, checked against the
MD5 published on Zenodo, then extracted there. A partial download is resumed.

Usage:  uv run python scripts/download_fetal_planes.py
"""

from __future__ import annotations

import argparse
import time
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

from fetalscan.io_utils import file_digest, write_json
from fetalscan.paths import RAW_DIR

URL = "https://zenodo.org/records/3904280/files/FETAL_PLANES_ZENODO.zip?download=1"
EXPECTED_SIZE = 2_088_522_169
EXPECTED_MD5 = "2a5fcc2cefb789bcc0f6c1f73e0ea43f"
USER_AGENT = "fetalscan-dataset-downloader/0.1"


def download(url: str, dest: Path, expected_size: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have >= expected_size:
        part.replace(dest)
        return
    headers = {"User-Agent": USER_AGENT}
    if have:
        headers["Range"] = f"bytes={have}-"
        print(f"resuming from {have / 1e9:.2f} GB")
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        if have and resp.status != 206:  # server ignored the range request: start again
            have = 0
        mode = "ab" if have else "wb"
        done, last_report, t0 = have, 0.0, time.time()
        with part.open(mode) as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                frac = done / expected_size
                if frac - last_report >= 0.05:
                    rate = (done - have) / max(time.time() - t0, 1e-6) / 1e6
                    print(f"{frac:6.1%}  {done / 1e9:.2f} GB  {rate:.1f} MB/s", flush=True)
                    last_report = frac
    part.replace(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and extract FETAL_PLANES_DB.")
    parser.add_argument("--out-dir", type=Path, default=RAW_DIR / "fetal_planes_db")
    args = parser.parse_args()

    zip_path = args.out_dir / "FETAL_PLANES_ZENODO.zip"
    if not zip_path.exists():
        download(URL, zip_path, EXPECTED_SIZE)
    size = zip_path.stat().st_size
    print(f"zip size: {size:,} bytes (expected {EXPECTED_SIZE:,})")
    md5 = file_digest(zip_path, "md5")
    print(f"md5: {md5} (expected {EXPECTED_MD5})")
    if size != EXPECTED_SIZE or md5 != EXPECTED_MD5:
        raise SystemExit("Download does not match the published size/MD5. Delete it and retry.")

    marker = args.out_dir / "extracted.ok"
    if not marker.exists():
        print("extracting ...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(args.out_dir)
        marker.write_text("ok\n", encoding="utf-8")
    write_json(
        args.out_dir / "download_info.json",
        {
            "source": "Zenodo record 3904280",
            "doi": "10.5281/zenodo.3904280",
            "licence": "CC BY 4.0",
            "url": URL,
            "size_bytes": size,
            "md5": md5,
            "md5_matches_published": md5 == EXPECTED_MD5,
            "downloaded_or_verified": datetime.now().astimezone().isoformat(timespec="seconds"),
        },
    )
    print("done")


if __name__ == "__main__":
    main()
