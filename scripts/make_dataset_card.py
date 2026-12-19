"""Write docs/dataset_card.md, the checks behind it, and a sample grid.

Inputs: ``reports/data_summary.json`` (scripts/build_splits.py),
``reports/plane_check_data_summary.json`` (scripts/build_plane_check_split.py), the Roboflow export's
metadata and READMEs, ``configs/data.yaml``, and the raw images for a few checks.

Outputs:
* ``reports/dataset_checks.json``: numbers behind the card's "what the files are" section
* ``docs/dataset_card.md``
* ``reports/figures/scans/dataset_samples.png`` (git-ignored, because it shows dataset images)

    uv run python scripts/make_dataset_card.py
"""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image, ImageDraw

from fetalscan.io_utils import read_json, read_yaml, write_json, write_text
from fetalscan.paths import (
    CONFIGS_DIR,
    DOCS_DIR,
    REPO_ROOT,
    REPORTS_DIR,
    SCAN_FIGURES_DIR,
    SPLITS_DIR,
)

SPLITS = ("train", "val", "test")
NOTES = {
    "hydracenphaly": "assumed; the folder name could also be read as hydrocephaly",
    "m-magna": "assumed",
    "polencephaly": "assumed",
}


def load_files() -> list[dict[str, str]]:
    with (SPLITS_DIR / "roboflow_files.csv").open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def run_checks(files: list[dict[str, str]], cfg: dict) -> dict:
    """Facts about the files that the card reports, measured on the raw images."""
    fp_images = REPO_ROOT / cfg["fetal_planes_db"]["root"] / "Images"
    by_source = defaultdict(list)
    for f in files:
        by_source[f["source"]].append(f)

    # 1. Normal sources vs their FETAL_PLANES_DB originals.
    aspect, to_original = [], []
    for source, copies in by_source.items():
        if copies[0]["class_name"] != "normal":
            continue
        original = fp_images / f"{source}.png"
        if not original.exists():
            continue
        with Image.open(original) as im:
            aspect.append(im.width / im.height)
            h0 = imagehash.phash(im.convert("RGB").resize((640, 640)))
        unsuffixed = [c for c in copies if c["aug_index"] == ""]
        to_original.append(
            min(h0 - imagehash.phash(Image.open(REPO_ROOT / c["path"])) for c in unsuffixed)
        )

    # 2. Are the un-suffixed copies of one source the same picture? (They would be if unedited.)
    spreads = []
    for copies in by_source.values():
        plain = [c for c in copies if c["aug_index"] == ""]
        if len(plain) >= 2:
            hs = [int(c["phash"], 16) for c in plain]
            spreads.append(max(bin(a ^ b).count("1") for a in hs for b in hs))
    threshold = cfg["roboflow"]["phash_threshold"]

    # 3. Copies per picture, normal vs the anomaly classes.
    def copies_per_image(rows):
        return len(rows) / len({r["image_id"] for r in rows})

    normal = [f for f in files if f["class_name"] == "normal"]
    anomaly = [f for f in files if f["class_name"] != "normal"]

    # 4. Project metadata counts vs folder counts.
    meta = read_json(REPO_ROOT / "data/raw/roboflow/metadata.json")
    folder = defaultdict(int)
    for f in files:
        folder[f["class_name"]] += 1
    mismatch = {
        c: {"metadata": n, "folders": folder.get(c, 0)}
        for c, n in sorted(meta["classes"].items())
        if n != folder.get(c, 0)
    }
    return {
        "generated_by": "scripts/make_dataset_card.py",
        "normal_sources_found_in_fetal_planes_db": len(aspect),
        "normal_original_aspect_ratio": {
            "min": round(min(aspect), 3),
            "median": round(statistics.median(aspect), 3),
            "max": round(max(aspect), 3),
        },
        "normal_unsuffixed_copy_vs_original_stretched_phash": {
            "median": statistics.median(to_original),
            "max": max(to_original),
            "within_threshold": sum(d <= threshold for d in to_original),
            "phash_threshold": threshold,
        },
        "sources_with_several_unsuffixed_copies": len(spreads),
        "of_which_copies_differ": sum(s > threshold for s in spreads),
        "median_max_phash_distance_between_unsuffixed_copies": statistics.median(spreads),
        "files_per_image": {
            "normal": round(copies_per_image(normal), 1),
            "anomaly_classes": round(copies_per_image(anomaly), 1),
        },
        "metadata_vs_folder_counts": mismatch,
    }


def sample_grid(files: list[dict[str, str]], classes: dict[str, str], per_class: int = 4) -> Path:
    tile, label_w = 150, 210
    chosen = defaultdict(dict)  # class -> image_id -> path (prefer an un-suffixed copy)
    for f in sorted(files, key=lambda f: (f["aug_index"] != "", f["path"])):
        if f["split"] == "excluded":
            continue
        images = chosen[f["class_name"]]
        if f["image_id"] not in images and len(images) < per_class:
            images[f["image_id"]] = f["path"]
    sheet = Image.new("L", (label_w + per_class * tile, len(classes) * tile), 255)
    draw = ImageDraw.Draw(sheet)
    for row, (cls, name) in enumerate(classes.items()):
        draw.text((6, row * tile + tile // 2 - 12), f"{name}\n({cls})", fill=0)
        for col, path in enumerate(chosen[cls].values()):
            with Image.open(REPO_ROOT / path) as im:
                sheet.paste(
                    im.convert("L").resize((tile, tile)), (label_w + col * tile, row * tile)
                )
    out = SCAN_FIGURES_DIR / "dataset_samples.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def fmt(n: int) -> str:
    return f"{n:,}"


def card(summary: dict, plane: dict, checks: dict, cfg: dict) -> str:
    classes = cfg["classes"]
    t = summary["totals"]
    leak = summary["export_split_leakage"]
    pc = summary["per_class"]
    n_sources_normal = pc["normal"]["sources"]
    aspect = checks["normal_original_aspect_ratio"]
    orig = checks["normal_unsuffixed_copy_vs_original_stretched_phash"]
    fpi = checks["files_per_image"]
    no_val = [classes[c] for c in classes if pc[c]["split"]["val"]["images"] == 0]
    no_test = [classes[c] for c in classes if pc[c]["split"]["test"]["images"] == 0]
    one_case = [classes[c] for c in classes if pc[c]["cases"] == 1]
    created = read_json(REPO_ROOT / "data/raw/roboflow/metadata.json")["created"][:10]
    excl = plane["excluded"]
    overlap = plane["excluded_patients_overlapping_roboflow"]
    kept_pictures = {c: pc[c]["images"] - pc[c]["excluded_images"] for c in classes}
    anomaly_pictures = sum(n for c, n in kept_pictures.items() if c != "normal")
    min_pictures = min(n for c, n in kept_pictures.items() if c != "normal")
    max_pictures = max(n for c, n in kept_pictures.items() if c != "normal")
    under_30 = [classes[c] for c in classes if pc[c]["images"] - pc[c]["excluded_images"] < 30]
    lines: list[str] = []
    add = lines.append

    add("# Dataset card\n")
    add(
        "Generated by `scripts/make_dataset_card.py` from `reports/data_summary.json` "
        "(`scripts/build_splits.py`), `reports/plane_check_data_summary.json` "
        "(`scripts/build_plane_check_split.py`) and `reports/dataset_checks.json`. "
        "Do not edit by hand: rerun the scripts.\n"
    )
    add("## 1. Main dataset: Fetal Brain Abnormalities Ultrasound (Roboflow Universe)\n")
    add("| Item | Value |\n|---|---|")
    add(
        "| Source | Roboflow Universe, workspace `hritwik-trivedi-gkgrv`, project "
        "`fetal-brain-abnormalities-ultrasound`: "
        "<https://universe.roboflow.com/hritwik-trivedi-gkgrv/fetal-brain-abnormalities-ultrasound> |"
    )
    add('| Provided by | "a Roboflow user"; no author, hospital or original source is named |')
    add("| Licence | CC BY 4.0 (attribution required) |")
    add(
        f"| Version | {summary['version']} (the only version), created {created}; "
        'downloaded as the classification "folder" export |'
    )
    add("| Format | one folder per class, one label per image (the project is not multi-label) |")
    add(f"| Files | {fmt(t['files'])} JPEG files, all 640 × 640 pixels, grey-scale content |")
    add(
        "| Processing by Roboflow | auto-orient; resize to 640 × 640 by **stretching**; "
        "no Roboflow augmentation |\n"
    )

    add("### What the files turned out to be\n")
    add(
        f"1. **Most files are augmented copies.** The {fmt(t['files'])} files come from "
        f"{t['sources']} source images (the uploader's `_aug_N` copies share a source name), which "
        f"are {t['images']} distinct pictures after merging duplicates. Seen by eye, the copies are "
        "rotated (with a grey fill), flipped (also upside down), zoomed and re-contrasted. Copies without an "
        f"`_aug_` suffix are edited too: of the {checks['sources_with_several_unsuffixed_copies']} "
        "sources that have several un-suffixed copies, "
        f"{checks['of_which_copies_differ']} have copies that differ (pHash distance above "
        f"{orig['phash_threshold']}), so for the anomaly images we cannot tell which copy, if any, is the "
        "unedited original. On average "
        f"a normal picture has {fpi['normal']} files and an anomaly picture "
        f"{fpi['anomaly_classes']}, so file counts overstate the anomaly classes."
    )
    add(
        f"2. **The normal class is FETAL_PLANES_DB.** All {n_sources_normal} normal source images "
        "are FETAL_PLANES_DB brain images (file names `PatientNNNNN_PlaneN_i_of_n`, "
        f"{pc['normal']['cases']} patients). Every anomaly image comes from another, unnamed source. "
        "So normal and abnormal images differ in source (and so, probably, in hospital, machine and "
        "image style) as well as in anatomy: a model can learn to tell the sources apart. This is the mixing that the project brief "
        "wanted to avoid; it is built into this dataset."
    )
    add(
        f"3. **Images are stretched.** The FETAL_PLANES_DB originals of the normals are "
        f"{aspect['min']}–{aspect['max']} times wider than high (median {aspect['median']}); "
        "Roboflow squeezed them to a square. Their un-suffixed copies match the originals squeezed "
        f"to 640 × 640 (median pHash distance {orig['median']}, at most {orig['max']}). The anomaly "
        "images were presumably stretched too, from unknown sizes. Real uploads are not stretched."
    )
    add(
        "4. **On-screen marks differ by source.** The FETAL_PLANES_DB originals carry a "
        "machine logo, a settings text panel, a grey-scale bar and depth ticks. In the "
        "Roboflow normal copies the logo and text panel are erased (checked against the "
        "originals), but the grey-scale bar and depth ticks remain. The anomaly images look "
        "cropped and show no such marks. Seen by eye on sample sheets; M2 (preprocessing) "
        "crops to the scan sector and measures what is left."
    )
    add(
        f"5. **The export's own split leaks.** {leak['valid']['files_whose_image_is_also_in_export_train']} "
        f"of {leak['valid']['files']} valid files and "
        f"{leak['test']['files_whose_image_is_also_in_export_train']} of {leak['test']['files']} test "
        "files are copies of a picture that is also in the export's train split. Results on that "
        "split would be inflated, so it is not used."
    )
    add(
        f"6. **{t['excluded_images']} pictures carry two labels.** The same picture is filed under "
        "two classes (see the duplicate table). These pictures "
        f"({t['excluded_files']} files) are left out of training and evaluation."
    )
    if checks["metadata_vs_folder_counts"]:
        diffs = ", ".join(
            f"{c} {v['metadata']} vs {v['folders']}"
            for c, v in checks["metadata_vs_folder_counts"].items()
        )
        add(
            "7. **Metadata counts differ slightly from the folders** (project metadata vs exported "
            f"folders: {diffs}). The folders are used."
        )
    add("")

    add("### Classes before and after de-duplication\n")
    add(
        "Files = files in the export. Sources = distinct source names. Pictures = distinct pictures "
        "after merging duplicates. Cases = case groups used for splitting (see below). Left out = "
        "pictures filed under two classes.\n"
    )
    add(
        "| Class | Folder | Files | Export train / valid / test | Sources | Pictures | Cases | Left out |"
    )
    add("|---|---|---:|---|---:|---:|---:|---:|")
    for cls, name in classes.items():
        s = pc[cls]
        e = s["export_split_files"]
        add(
            f"| {name} | `{cls}` | {s['files']} | {e.get('train', 0)} / {e.get('valid', 0)} / "
            f"{e.get('test', 0)} | {s['sources']} | {s['images']} | {s['cases']} | "
            f"{s['excluded_images']} |"
        )
    add(
        f"| **Total** | | **{fmt(t['files'])}** | | **{t['sources']}** | **{t['images']}** | "
        f"**{t['cases']}** | **{t['excluded_images']}** |\n"
    )

    add("### How duplicates and cases were found\n")
    add(
        "* **Source name.** Roboflow's `.rf.<hash>`, the `_png_jpg` tag and the uploader's `_aug_N` "
        "suffix are stripped; files with the same remaining name are copies of one source."
    )
    add(
        "* **Same picture under two names.** Files with identical bytes (MD5), or whose 64-bit "
        f"pHash (plain or mirrored) differs in at most {summary['phash_threshold']} bits, link "
        "their sources. The threshold was set by viewing pairs: every pair at 0–6 bits was the "
        "same picture, and different pictures start at 8. Because the copies are heavily edited, "
        "`scripts/find_near_duplicates.py` also ranked all cross-case pairs by DINO ViT-S/16 "
        "embedding similarity; the top 48 were checked by eye and showed no further duplicates."
    )
    add(
        "* **Cases.** FETAL_PLANES_DB names carry a patient number, so normals are grouped by "
        "patient. Anomaly names look like `Copy-of-<class>-<number><letter>`: images of one class "
        "that share the number look like frames of one case, so they form one case. The number "
        "may be a case number or a gestational week; grouping on it can only make the split "
        "stricter. There are no patient IDs for the anomaly images, so two cases could still be "
        "the same fetus."
    )
    add("* Linked sources join one case group, so a duplicate never crosses splits.\n")
    add("| Source A | Source B | Evidence |\n|---|---|---|")
    for d in summary["duplicate_links"]:
        add(f"| `{d['source_a']}` | `{d['source_b']}` | {d['reason']} |")
    add("")

    add("### Our split\n")
    r = summary["split_ratios"]
    add(
        f"Whole case groups go to train / val / test, aiming at {r['train']:.0%} / {r['val']:.0%} / "
        f"{r['test']:.0%} of each class's pictures, with seed {summary['seed']} "
        "(`fetalscan.data.assign_splits`). Rare classes are placed first. A class with one case "
        "goes to train only; with two cases, one goes to train and one to test; with three or more, "
        "each split gets at least one. Saved as `data/splits/{train,val,test}.csv` "
        "(every file is listed in `data/splits/roboflow_files.csv`).\n"
    )
    add(
        "| Class | Train cases / pictures / files | Val cases / pictures / files | Test cases / pictures / files |"
    )
    add("|---|---|---|---|")
    for cls, name in classes.items():
        sp = pc[cls]["split"]
        add(
            f"| {name} | "
            + " | ".join(f"{sp[k]['cases']} / {sp[k]['images']} / {sp[k]['files']}" for k in SPLITS)
            + " |"
        )
    add(
        "| **Total** | "
        + " | ".join(
            f"**{t['split'][k]['cases']} / {t['split'][k]['images']} / {t['split'][k]['files']}**"
            for k in SPLITS
        )
        + " |\n"
    )
    add("**What this means**\n")
    add(
        f"* After de-duplication, {len(under_30)} of 16 classes have fewer than 30 pictures: "
        + ", ".join(under_30)
        + "."
    )
    add(
        f"* {len(one_case)} classes have a single case, so they cannot appear in both training and "
        "test: " + ", ".join(one_case) + ". Test metrics for them cannot be measured."
    )
    add(f"* No validation pictures: {', '.join(no_val)}.")
    add(f"* No test pictures: {', '.join(no_test)}.")
    add(
        f"* The test set has {t['split']['test']['images']} pictures in "
        f"{t['split']['test']['cases']} cases, so every test metric has a wide confidence interval.\n"
    )

    add("### Limitations\n")
    add(
        f"* Small: {anomaly_pictures} anomaly pictures in 15 classes, {min_pictures} to {max_pictures} "
        "per class (after de-duplication, conflicts left out)."
    )
    add("* One unnamed source for all anomalies; normals come from a different source (item 2).")
    add("* No patient IDs for the anomaly images; cases come from file names (see above).")
    add(
        "* All images are stretched to a square, and the anomaly images exist only as edited copies."
    )
    add(
        "* Labels were made by an unknown annotator; they cannot be checked against reports. Some "
        "pictures show more than one finding (item 6).\n"
    )

    add("## 2. Plane-check dataset: FETAL_PLANES_DB\n")
    add("| Item | Value |\n|---|---|")
    add(
        '| Source | Burgos-Artizzu X. P. et al., "Evaluation of deep convolutional neural networks '
        'for automatic classification of common maternal fetal ultrasound planes", Scientific '
        "Reports 10, 10200 (2020), doi:10.1038/s41598-020-67076-5 |"
    )
    add(
        "| Record | Zenodo record 3904280, doi:10.5281/zenodo.3904280, file `FETAL_PLANES_ZENODO.zip` "
        "(2,088,522,169 bytes, MD5 `2a5fcc2cefb789bcc0f6c1f73e0ea43f`, checked after download) |"
    )
    add("| Licence | CC BY 4.0 (attribution required) |")
    add(
        f"| Content | {fmt(plane['images'])} PNG images from {fmt(plane['patients'])} patients, two "
        "hospitals, several operators and machines, labelled by plane |"
    )
    add(
        f"| Image sizes | {plane['distinct_image_sizes']} different sizes; most common: "
        + ", ".join(f"{k} ({v})" for k, v in list(plane["image_sizes"].items())[:4])
        + " |\n"
    )
    add("| Plane | Images |\n|---|---:|")
    for k, v in plane["by_plane"].items():
        add(f"| {k} | {fmt(v)} |")
    add("")
    add("| Brain sub-plane | Images |\n|---|---:|")
    for k, v in plane["by_brain_plane"].items():
        add(f"| {k} | {fmt(v)} |")
    add("")
    add(
        "**Labels for the plane check.** Brain plane (1): trans-thalamic, trans-cerebellum and "
        'trans-ventricular. Other image (0): abdomen, femur, thorax, maternal cervix and "Other". '
        f"Left out: {fmt(excl['brain image in a non-standard plane'])} brain images in a "
        f"non-standard plane, and all {fmt(excl['patient of the Roboflow normal class'])} images of "
        f"the {len(overlap)} patients whose brain images are the Roboflow normal class (patient "
        f"numbers {min(overlap)}–{max(overlap)}), so the "
        "plane check never sees them.\n"
    )
    add(
        "**Split, by patient.** The paper's test patients are our test set; the paper's training "
        "patients are split by patient into train and val. Saved as "
        "`data/splits/plane_check_{train,val,test}.csv`.\n"
    )
    add("| Split | Patients | Brain plane | Other image |\n|---|---:|---:|---:|")
    for k in SPLITS:
        s = plane["split"][k]
        add(f"| {k} | {fmt(s['patients'])} | {fmt(s['brain_plane'])} | {fmt(s['other_image'])} |")
    add("")
    add(
        "FETAL_PLANES_DB is used only for the plane check, never as a source of normal images for "
        "the 16-class model.\n"
    )

    add("## 3. Class names\n")
    add(
        "Several folder names are misspelled. The app and the reports use the display names below; "
        "the ones marked *assumed* are our reading and need confirming.\n"
    )
    add("| Folder | Display name | Note |\n|---|---|---|")
    for cls, name in classes.items():
        add(f"| `{cls}` | {name} | {NOTES.get(cls, '')} |")
    add("")

    add("## 4. Sample images\n")
    add(
        "`reports/figures/scans/dataset_samples.png` shows up to four different pictures per class. "
        "It is generated by this script and not committed, because it shows dataset images.\n"
    )
    add("## 5. Attribution\n")
    add(
        "* *Fetal Brain Abnormalities Ultrasound*, provided by a Roboflow user, Roboflow Universe, "
        "<https://universe.roboflow.com/hritwik-trivedi-gkgrv/fetal-brain-abnormalities-ultrasound>, "
        "CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>)."
    )
    add(
        "* *FETAL_PLANES_DB: Common maternal-fetal ultrasound images*, Burgos-Artizzu et al., "
        "Zenodo, doi:10.5281/zenodo.3904280, CC BY 4.0. Its normal brain images also appear, "
        "stretched and augmented, in the Roboflow dataset above."
    )
    add(
        "* No images from either dataset are stored in this repository; the split CSVs hold "
        "file names and labels only."
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    cfg = read_yaml(CONFIGS_DIR / "data.yaml")
    summary = read_json(REPORTS_DIR / "data_summary.json")
    plane = read_json(REPORTS_DIR / "plane_check_data_summary.json")
    files = load_files()
    checks = run_checks(files, cfg)
    write_json(REPORTS_DIR / "dataset_checks.json", checks)
    grid = sample_grid(files, cfg["classes"])
    write_text(DOCS_DIR / "dataset_card.md", card(summary, plane, checks, cfg))
    print(
        f"wrote docs/dataset_card.md, reports/dataset_checks.json and {grid.relative_to(REPO_ROOT)}"
    )


if __name__ == "__main__":
    main()
