"""Preprocess every image once and cache the results for training and evaluation.

The cache holds exactly what ``fetalscan.preprocess`` returns at runtime (uint8, 224 x 224), so
training sees the same pixels the app does; augmentation is applied on top while training.

Writes, under data/processed/ (git-ignored):
- ``<name>.npy``: uint8 array (N, 224, 224), opened later as a memory map;
- ``<name>_index.csv``: one row per image, in array order (path, label, split, ...);
- ``<name>.json``: preprocessing version and a fingerprint of preprocess.py, checked on load.

``name`` is ``roboflow`` (the 16-class data, excluded files left out) and ``plane_check``
(FETAL_PLANES_DB, all three splits). Also writes reports/preprocess_summary.json: per class, the
share of the frame inside the scan area, the crop aspect ratio and how often marks were removed.
"""

from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd

from fetalscan import preprocess as pp
from fetalscan.datasets_cache import cache_fingerprint
from fetalscan.io_utils import read_yaml, write_json
from fetalscan.paths import CONFIGS_DIR, PROCESSED_DIR, REPO_ROOT, REPORTS_DIR, SPLITS_DIR


def _one(rel_path: str) -> tuple[np.ndarray, float, float, int, float]:
    prep = pp.preprocess_file(REPO_ROOT / rel_path)
    x0, y0, x1, y1 = prep.crop_box
    blanked = float(prep.text_mask.mean())
    return (
        prep.image,
        float(prep.scan_mask.mean()),
        (x1 - x0) / (y1 - y0),
        int(prep.inpaint_mask.sum()),
        blanked,
    )


def build(name: str, index: pd.DataFrame, workers: int) -> list[tuple]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(
        PROCESSED_DIR / f"{name}.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(len(index), pp.OUTPUT_SIZE, pp.OUTPUT_SIZE),
    )
    stats = []
    start = time.perf_counter()
    with Pool(workers) as pool:
        for i, (img, kept, aspect, inpainted, blanked) in enumerate(
            pool.imap(_one, index["path"].tolist(), chunksize=8)
        ):
            out[i] = img
            stats.append((kept, aspect, inpainted, blanked))
            if (i + 1) % 1000 == 0:
                print(f"  {name}: {i + 1}/{len(index)}", flush=True)
    out.flush()
    del out
    index.to_csv(PROCESSED_DIR / f"{name}_index.csv", index=False, lineterminator="\n")
    write_json(
        PROCESSED_DIR / f"{name}.json",
        {
            "preprocess_version": pp.PREPROCESS_VERSION,
            "fingerprint": cache_fingerprint(),
            "count": len(index),
            "size": pp.OUTPUT_SIZE,
            "seconds": round(time.perf_counter() - start, 1),
        },
    )
    print(f"{name}: {len(index)} images in {time.perf_counter() - start:.0f} s")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    parser.add_argument("--only", choices=["roboflow", "plane_check"])
    args = parser.parse_args()
    cfg = read_yaml(CONFIGS_DIR / "data.yaml")
    display = dict(cfg["classes"])

    if args.only in (None, "roboflow"):
        files = pd.read_csv(SPLITS_DIR / "roboflow_files.csv")
        files = files[files["split"] != "excluded"].reset_index(drop=True)
        cols = ["path", "label", "class_name", "split", "image_id", "n_copies", "group"]
        index = files[cols]
        stats = build("roboflow", index, args.workers)
        per_class: dict[str, list[tuple]] = defaultdict(list)
        for cls, s in zip(index["class_name"], stats, strict=True):
            per_class[cls].append(s)
        summary = {}
        for folder, rows in ((f, per_class[f]) for f in display if per_class.get(f)):
            arr = np.array(rows)
            summary[folder] = {
                "display_name": display[folder],
                "files": len(rows),
                "scan_area_share_median": round(float(np.median(arr[:, 0])), 3),
                "scan_area_share_min": round(float(arr[:, 0].min()), 3),
                "crop_aspect_median": round(float(np.median(arr[:, 1])), 3),
                "files_with_inpainted_colour_marks": int((arr[:, 2] > 0).sum()),
                "files_with_text_strokes_blanked": int((arr[:, 3] > 0).sum()),
            }
        write_json(
            REPORTS_DIR / "preprocess_summary.json",
            {
                "produced_by": "scripts/preprocess_dataset.py",
                "preprocess_version": pp.PREPROCESS_VERSION,
                "note": (
                    "Per class, over all Roboflow files except the excluded ones. Shares are of the "
                    "working-size frame (longer side 640 px). 'Text strokes blanked' counts files "
                    "where thin bright strokes on a flat background were set to black."
                ),
                "classes": summary,
            },
        )

    if args.only in (None, "plane_check"):
        parts = []
        for split in ("train", "val", "test"):
            part = pd.read_csv(SPLITS_DIR / f"plane_check_{split}.csv")
            part.insert(1, "split", split)
            parts.append(part)
        build("plane_check", pd.concat(parts, ignore_index=True), args.workers)


if __name__ == "__main__":
    main()
