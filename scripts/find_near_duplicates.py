"""List pairs of source images that may be the same picture under two names, for review by eye.

pHash only matches copies made with the same transform. The uploader's copies are rotated, flipped,
zoomed and re-contrasted, so this script also compares self-supervised image embeddings (DINO
ViT-S/16, averaged over the four flips), which are good at finding edited copies. For every pair of
sources that are in different cases, it takes the highest similarity between any of their copies and
writes the top pairs to a CSV and to a contact sheet (the sheet shows scans, so it is git-ignored).

Pairs confirmed by eye go into ``confirmed_duplicates`` in ``configs/data.yaml``.

    uv run python scripts/find_near_duplicates.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from fetalscan import data
from fetalscan.paths import REPO_ROOT, REPORTS_DIR, SCAN_FIGURES_DIR


def embed(paths: list[Path], model_name: str, batch_size: int) -> np.ndarray:
    import timm
    import torch
    from PIL import Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model(model_name, pretrained=True, num_classes=0).eval().to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)
    size = cfg["input_size"][-1]
    features = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            batch = []
            for p in paths[start : start + batch_size]:
                with Image.open(p) as im:
                    arr = np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC))
                batch.append(arr)
            x = torch.from_numpy(np.stack(batch)).to(device).permute(0, 3, 1, 2).float() / 255
            x = (x - mean) / std
            views = [x, x.flip(3), x.flip(2), x.flip(2).flip(3)]
            f = sum(torch.nn.functional.normalize(model(v), dim=1) for v in views)
            features.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
    return np.concatenate(features)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "data/raw/roboflow/v1-folder")
    parser.add_argument("--model", default="vit_small_patch16_224.dino")
    parser.add_argument("--top", type=int, default=48, help="number of candidate pairs to list")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    records = data.index_class_folders(args.root)
    paths = [args.root / r.path for r in records]
    print(f"{len(records)} files; embedding with {args.model} ...")
    feats = embed(paths, args.model, args.batch_size)
    sim = feats @ feats.T

    source = np.array([r.source for r in records])
    key = np.array([data.case_key(r.class_name, r.source) for r in records])
    np.fill_diagonal(sim, -1.0)

    # How well the embedding finds copies: is a file's nearest neighbour a copy of its own source?
    has_copy = np.array([(source == s).sum() > 1 for s in source])
    nearest = sim.argmax(axis=1)
    hit = (source[nearest] == source)[has_copy].mean()
    same_source = sim[(source[:, None] == source[None, :]) & ~np.eye(len(source), dtype=bool)]
    print(f"nearest neighbour is a copy of the same source for {hit:.1%} of files that have copies")
    print(
        "similarity between copies of one source: "
        f"median {np.median(same_source):.3f}, 5th percentile {np.percentile(same_source, 5):.3f}"
    )

    # Highest similarity for every pair of sources in different cases.
    best: dict[tuple[str, str], tuple[float, int, int]] = {}
    cross = key[:, None] != key[None, :]
    rows, cols = np.nonzero(np.triu(cross & (sim > 0.5), k=1))
    for i, j in zip(rows, cols, strict=True):
        a, b = sorted((source[i], source[j]))
        if (a, b) not in best or sim[i, j] > best[(a, b)][0]:
            best[(a, b)] = (float(sim[i, j]), int(i), int(j))
    ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[: args.top]

    class_of = {r.source: r.class_name for r in records}
    out_csv = REPORTS_DIR / "near_duplicate_candidates.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["rank", "similarity", "source_a", "class_a", "source_b", "class_b"])
        for rank, ((a, b), (s, _i, _j)) in enumerate(ranked):
            writer.writerow([rank, f"{s:.4f}", a, class_of[a], b, class_of[b]])
    print(f"wrote {out_csv.relative_to(REPO_ROOT)}")

    from PIL import Image, ImageDraw

    tile, per_row = 170, 4
    n_rows = (len(ranked) + per_row - 1) // per_row
    sheet = Image.new("RGB", (per_row * (2 * tile + 12), n_rows * (tile + 30)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, ((_a, _b), (s, i, j)) in enumerate(ranked):
        x, y = (k % per_row) * (2 * tile + 12), (k // per_row) * (tile + 30)
        for n, idx in enumerate((i, j)):
            with Image.open(paths[idx]) as im:
                sheet.paste(im.convert("RGB").resize((tile, tile)), (x + n * tile, y + 28))
        draw.text((x + 2, y + 1), f"#{k} sim={s:.3f}", fill="black")
        draw.text((x + 2, y + 14), f"{source[i][8:30]} | {source[j][8:30]}", fill="black")
    out_png = SCAN_FIGURES_DIR / "near_duplicate_candidates.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    print(f"wrote {out_png.relative_to(REPO_ROOT)} (git-ignored: shows scans)")
    for rank, ((a, b), (s, _i, _j)) in enumerate(ranked):
        print(f"#{rank:2d} {s:.3f}  {a}  <->  {b}")


if __name__ == "__main__":
    main()
