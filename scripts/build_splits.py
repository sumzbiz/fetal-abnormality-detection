"""Index the Roboflow export, merge duplicate files into images and cases, and write the splits.

Steps:
1. List every file of the class-folder export and parse its source image from the file name.
2. Link sources that show the same picture: identical bytes, pHash (plain or mirrored) within
   ``phash_threshold``, or confirmed by eye (``configs/data.yaml``).
3. Merge linked sources into images, and images into case groups (same patient, or same class and
   case number; see ``fetalscan.data.case_key``). A picture filed under two classes is a label
   conflict and is left out.
4. Assign whole case groups to train / val / test, stratified by class (``fetalscan.data.assign_splits``).

Outputs (generated, never edited by hand):
* ``data/splits/roboflow_files.csv``: every file with its source, image, case group and split
* ``data/splits/{train,val,test}.csv``: the files of each split, with the class index
* ``reports/data_summary.json``: the counts used by ``docs/dataset_card.md``

    uv run python scripts/build_splits.py
"""

from __future__ import annotations

from collections import Counter, defaultdict

from fetalscan import data
from fetalscan.io_utils import read_yaml, write_csv, write_json
from fetalscan.paths import CONFIGS_DIR, REPO_ROOT, REPORTS_DIR, SPLITS_DIR

CONFLICT_REASON = "same picture filed under two classes"
FILE_COLUMNS = [
    "path", "export_split", "class_name", "label", "source", "aug_index", "image_id", "n_copies",
    "case_key", "group", "split", "excluded_reason", "md5", "phash", "phash_mirrored",
]  # fmt: skip
SPLIT_COLUMNS = ["path", "label", "class_name", "image_id", "n_copies", "group"]


def find_links(records, md5, plain, mirrored, threshold, confirmed):
    """Pairs of different sources that show the same picture -> reason."""
    links: dict[tuple[str, str], str] = {}
    by_md5 = defaultdict(set)
    for r, h in zip(records, md5, strict=True):
        by_md5[h].add(r.source)
    for sources in by_md5.values():
        first, *rest = sorted(sources)
        for s in rest:
            links[(first, s)] = "identical bytes"
    best: dict[tuple[str, str], int] = {}
    for i, j, d in data.near_duplicate_pairs(plain, mirrored, threshold):
        a, b = sorted((records[i].source, records[j].source))
        if a != b:
            best[(a, b)] = min(d, best.get((a, b), 64))
    for pair, d in best.items():
        links.setdefault(pair, f"pHash distance {d}")
    for a, b in confirmed:
        links.setdefault(tuple(sorted((a, b))), "confirmed by eye")
    return dict(sorted(links.items()))


def main() -> None:
    cfg = read_yaml(CONFIGS_DIR / "data.yaml")
    rcfg = cfg["roboflow"]
    root = REPO_ROOT / rcfg["root"]
    classes = list(cfg["classes"])
    records = data.index_class_folders(root)
    if not records:
        raise SystemExit(f"no images under {root}; run scripts/download_data.py first")
    unknown = sorted({r.class_name for r in records} - set(classes))
    if unknown:
        raise SystemExit(f"class folders missing from configs/data.yaml: {unknown}")

    class_of: dict[str, str] = {}
    for r in records:
        if class_of.setdefault(r.source, r.class_name) != r.class_name:
            raise SystemExit(f"source {r.source!r} appears in two class folders")

    print(f"hashing {len(records)} files ...")
    md5 = [data.file_md5(root / r.path) for r in records]
    hashes = [data.perceptual_hashes(root / r.path) for r in records]
    plain, mirrored = [h for h, _ in hashes], [m for _, m in hashes]
    links = find_links(
        records,
        md5,
        plain,
        mirrored,
        rcfg["phash_threshold"],
        rcfg.get("confirmed_duplicates") or [],
    )
    grouping = data.group_sources(class_of, links)

    images_in = defaultdict(set)  # (group, class) -> image ids, conflicts left out
    for source, cls in class_of.items():
        if source not in grouping.conflicts:
            images_in[(grouping.group_of[source], cls)].add(grouping.image_of[source])
    group_sizes: dict[str, dict[str, int]] = defaultdict(dict)
    for (group, cls), images in images_in.items():
        group_sizes[group][cls] = len(images)
    ratios = [cfg["split_ratios"][s] for s in data.SPLITS]
    assignment = data.assign_splits(group_sizes, ratios=ratios, seed=cfg["seed"])

    n_copies = Counter(grouping.image_of[r.source] for r in records)
    rows = []
    for r, h, (p, m) in zip(records, md5, hashes, strict=True):
        image, group = grouping.image_of[r.source], grouping.group_of[r.source]
        excluded = r.source in grouping.conflicts
        rows.append(
            {
                "path": (root / r.path).relative_to(REPO_ROOT).as_posix(),
                "export_split": r.export_split,
                "class_name": r.class_name,
                "label": classes.index(r.class_name),
                "source": r.source,
                "aug_index": r.aug_index,
                "image_id": image,
                "n_copies": n_copies[image],
                "case_key": data.case_key(r.class_name, r.source),
                "group": group,
                "split": "excluded" if excluded else assignment[group],
                "excluded_reason": CONFLICT_REASON if excluded else None,
                "md5": h,
                "phash": f"{p:016x}",
                "phash_mirrored": f"{m:016x}",
            }
        )
    write_csv(SPLITS_DIR / "roboflow_files.csv", rows, FILE_COLUMNS)
    for split in data.SPLITS:
        write_csv(
            SPLITS_DIR / f"{split}.csv", [r for r in rows if r["split"] == split], SPLIT_COLUMNS
        )

    summary = summarise(rows, classes, cfg, links, grouping)
    write_json(REPORTS_DIR / "data_summary.json", summary)
    print_table(summary, classes)
    print("wrote data/splits/{roboflow_files,train,val,test}.csv and reports/data_summary.json")


def summarise(rows, classes, cfg, links, grouping) -> dict:
    per_class = {}
    for cls in classes:
        mine = [r for r in rows if r["class_name"] == cls]
        kept = [r for r in mine if r["split"] != "excluded"]
        split_stats = {}
        for split in data.SPLITS:
            in_split = [r for r in kept if r["split"] == split]
            split_stats[split] = {
                "cases": len({r["group"] for r in in_split}),
                "images": len({r["image_id"] for r in in_split}),
                "files": len(in_split),
            }
        per_class[cls] = {
            "display_name": cfg["classes"][cls],
            "files": len(mine),
            "export_split_files": dict(Counter(r["export_split"] for r in mine)),
            "sources": len({r["source"] for r in mine}),
            "images": len({r["image_id"] for r in mine}),
            "cases": len({r["group"] for r in kept}),
            "excluded_images": len({r["image_id"] for r in mine if r["split"] == "excluded"}),
            "excluded_files": len(mine) - len(kept),
            "split": split_stats,
        }

    # How often an image in the export's valid/test split also has a copy in the export's train split.
    export_train_images = {r["image_id"] for r in rows if r["export_split"] == "train"}
    leakage = {}
    for split in ("valid", "test"):
        files = [r for r in rows if r["export_split"] == split]
        leakage[split] = {
            "files": len(files),
            "files_whose_image_is_also_in_export_train": sum(
                r["image_id"] in export_train_images for r in files
            ),
        }

    kept = [r for r in rows if r["split"] != "excluded"]
    return {
        "generated_by": "scripts/build_splits.py",
        "dataset": "Roboflow Universe hritwik-trivedi-gkgrv/fetal-brain-abnormalities-ultrasound",
        "version": cfg["roboflow"]["version"],
        "seed": cfg["seed"],
        "split_ratios": cfg["split_ratios"],
        "phash_threshold": cfg["roboflow"]["phash_threshold"],
        "totals": {
            "files": len(rows),
            "sources": len({r["source"] for r in rows}),
            "images": len({r["image_id"] for r in rows}),
            "cases": len({r["group"] for r in kept}),
            "excluded_files": len(rows) - len(kept),
            "excluded_images": len({r["image_id"] for r in rows if r["split"] == "excluded"}),
            "split": {
                split: {
                    "cases": len({r["group"] for r in kept if r["split"] == split}),
                    "images": len({r["image_id"] for r in kept if r["split"] == split}),
                    "files": sum(r["split"] == split for r in kept),
                }
                for split in data.SPLITS
            },
        },
        "duplicate_links": [
            {"source_a": a, "source_b": b, "reason": reason} for (a, b), reason in links.items()
        ],
        "label_conflicts": sorted(grouping.conflicts),
        "export_split_leakage": leakage,
        "per_class": per_class,
    }


def print_table(summary: dict, classes: list[str]) -> None:
    head = f"{'class':27s} {'files':>5s} {'src':>4s} {'img':>4s} {'case':>4s} {'excl':>4s}"
    print(head + "   train c/img   val c/img   test c/img")
    for cls in classes:
        s = summary["per_class"][cls]
        parts = [f"{s['split'][k]['cases']:4d}/{s['split'][k]['images']:<4d}" for k in data.SPLITS]
        print(
            f"{cls:27s} {s['files']:5d} {s['sources']:4d} {s['images']:4d} {s['cases']:4d} "
            f"{s['excluded_images']:4d}   " + "   ".join(f"{p:>10s}" for p in parts)
        )
    t = summary["totals"]
    parts = [f"{t['split'][k]['cases']:4d}/{t['split'][k]['images']:<4d}" for k in data.SPLITS]
    print(
        f"{'TOTAL':27s} {t['files']:5d} {t['sources']:4d} {t['images']:4d} {t['cases']:4d} "
        f"{t['excluded_images']:4d}   " + "   ".join(f"{p:>10s}" for p in parts)
    )


if __name__ == "__main__":
    main()
