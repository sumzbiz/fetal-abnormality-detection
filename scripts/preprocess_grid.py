"""Before/after preprocessing sheets for every class and for FETAL_PLANES_DB planes.

Writes (scan figures are git-ignored):
- reports/figures/scans/preprocess_grid_roboflow.png: for each class, three pictures before and
  after preprocessing. Red: the scan-area outline; blue: thin text strokes blanked inside it;
  yellow: inpainted coloured marks;
- reports/figures/scans/preprocess_grid_fetal_planes.png: the same for FETAL_PLANES_DB planes.

The per-class statistics (reports/preprocess_summary.json) come from scripts/preprocess_dataset.py.
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from fetalscan import preprocess as pp
from fetalscan.io_utils import read_yaml
from fetalscan.paths import CONFIGS_DIR, REPO_ROOT, SCAN_FIGURES_DIR, SPLITS_DIR

TILE = 220
LABEL_H = 16


def _overlay(prep: pp.Preprocessed, gray_work: np.ndarray) -> np.ndarray:
    vis = cv2.cvtColor(gray_work, cv2.COLOR_GRAY2RGB)
    contours, _ = cv2.findContours(
        prep.scan_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    cv2.drawContours(vis, contours, -1, (255, 50, 50), 3)
    vis[prep.text_mask] = (0, 170, 255)  # text strokes blanked inside the scan area
    vis[prep.inpaint_mask] = (255, 200, 0)  # inpainted coloured marks
    h, w = vis.shape[:2]
    side = max(h, w)
    canvas = np.full((side, side, 3), 255, np.uint8)
    canvas[:h, :w] = vis
    return canvas


def _sheet(items: list[tuple[str, str]], path, columns: int = 3) -> None:
    rows = (len(items) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 2 * TILE, rows * (TILE + LABEL_H)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (label, rel) in enumerate(items):
        data = (REPO_ROOT / rel).read_bytes()
        decoded = pp.decode_image(data)
        prep = pp.preprocess_decoded(decoded)
        work = pp._resize_longer_side(decoded.gray, pp.WORK_SIZE)
        x = (k % columns) * 2 * TILE
        y = (k // columns) * (TILE + LABEL_H)
        sheet.paste(Image.fromarray(_overlay(prep, work)).resize((TILE, TILE)), (x, y + LABEL_H))
        after = Image.fromarray(prep.image).convert("RGB").resize((TILE, TILE))
        sheet.paste(after, (x + TILE, y + LABEL_H))
        draw.text((x + 3, y + 2), label[:60], fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    cfg = read_yaml(CONFIGS_DIR / "data.yaml")
    display = dict(cfg["classes"])

    files = pd.read_csv(SPLITS_DIR / "roboflow_files.csv")
    files = files[files["split"] != "excluded"]

    picks = []
    for folder in display:
        pool = files[(files["class_name"] == folder)].drop_duplicates("image_id")
        chosen = pool.sample(min(args.per_class, len(pool)), random_state=args.seed)
        picks += [(f"{display[folder]} ({r.split})", r.path) for r in chosen.itertuples()]
    _sheet(picks, SCAN_FIGURES_DIR / "preprocess_grid_roboflow.png")

    planes = pd.concat(
        pd.read_csv(SPLITS_DIR / f"plane_check_{s}.csv") for s in ("train", "val", "test")
    )
    fp_picks = []
    for plane in sorted(planes["plane"].unique()):
        pool = planes[planes["plane"] == plane]
        for idx in rng.choice(len(pool), size=min(3, len(pool)), replace=False):
            r = pool.iloc[int(idx)]
            name = r["brain_plane"] if r["plane"] == "Fetal brain" else r["plane"]
            fp_picks.append((f"FETAL_PLANES_DB: {name}", r["path"]))
    _sheet(fp_picks, SCAN_FIGURES_DIR / "preprocess_grid_fetal_planes.png")

    print("wrote", SCAN_FIGURES_DIR / "preprocess_grid_roboflow.png")
    print("wrote", SCAN_FIGURES_DIR / "preprocess_grid_fetal_planes.png")


if __name__ == "__main__":
    main()
