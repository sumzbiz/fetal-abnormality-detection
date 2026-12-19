"""Write the patient-level splits for the plane check, from FETAL_PLANES_DB.

* Label 1 ("brain plane"): fetal brain in one of the three standard axial planes (trans-thalamic,
  trans-cerebellum, trans-ventricular).
* Label 0 ("other image"): fetal abdomen, femur, thorax, maternal cervix and "Other" planes.
* Left out: brain images in a non-standard plane (``Brain_plane == "Other"``), and every image of the
  patients whose brain images form the Roboflow dataset's normal class, so that the plane check is
  never trained or tested on them.

The paper's test patients (``Train == 0``) are our test set. The paper's training patients are split
by patient into train and val (``val_fraction`` in ``configs/data.yaml``).

Outputs: ``data/splits/plane_check_{train,val,test,excluded}.csv`` and
``reports/plane_check_data_summary.json``.

    uv run python scripts/build_plane_check_split.py
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

from fetalscan import data
from fetalscan.io_utils import read_yaml, write_json
from fetalscan.paths import CONFIGS_DIR, REPO_ROOT, REPORTS_DIR, SPLITS_DIR

NON_STANDARD = "brain image in a non-standard plane"
OVERLAP = "patient of the Roboflow normal class"
COLUMNS = [
    "path",
    "label",
    "plane",
    "brain_plane",
    "patient",
    "machine",
    "operator",
    "width",
    "height",
]


def roboflow_normal_patients(cfg: dict) -> set[int]:
    root = REPO_ROOT / cfg["roboflow"]["root"]
    keys = {
        data.case_key(r.class_name, r.source)
        for r in data.index_class_folders(root)
        if r.class_name == "normal"
    }
    if not keys or not all(k.startswith("patient:") for k in keys):
        raise SystemExit("expected FETAL_PLANES_DB patient names in the Roboflow normal class")
    return {int(k.split(":")[1]) for k in keys}


def main() -> None:
    cfg = read_yaml(CONFIGS_DIR / "data.yaml")
    fcfg = cfg["fetal_planes_db"]
    root = REPO_ROOT / fcfg["root"]
    df = pd.read_csv(root / "FETAL_PLANES_DB_data.csv", sep=";", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    df = df.apply(lambda col: col.str.strip())
    df["Patient_num"] = df["Patient_num"].astype(int)
    df["Train"] = df["Train"].astype(int)

    sizes = []
    for name in df["Image_name"]:
        with Image.open(root / "Images" / f"{name}.png") as im:
            sizes.append(im.size)
    df["width"], df["height"] = zip(*sizes, strict=True)
    df["path"] = [
        (root / "Images" / f"{n}.png").relative_to(REPO_ROOT).as_posix() for n in df["Image_name"]
    ]

    brain = df["Plane"] == "Fetal brain"
    standard = df["Brain_plane"].isin(fcfg["positive_brain_planes"])
    df["label"] = (brain & standard).astype(int)
    overlap = roboflow_normal_patients(cfg)
    df["excluded_reason"] = None
    df.loc[brain & ~standard, "excluded_reason"] = NON_STANDARD
    df.loc[df["Patient_num"].isin(overlap), "excluded_reason"] = OVERLAP

    kept = df[df["excluded_reason"].isna()].copy()
    kept["split"] = np.where(kept["Train"] == 0, "test", "train")
    train_pool = kept[kept["split"] == "train"]
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=fcfg["val_fraction"], random_state=cfg["seed"]
    )
    _, val_idx = next(splitter.split(train_pool, groups=train_pool["Patient_num"]))
    kept.loc[train_pool.index[val_idx], "split"] = "val"

    out = kept.rename(
        columns={
            "Plane": "plane",
            "Brain_plane": "brain_plane",
            "Patient_num": "patient",
            "US_Machine": "machine",
            "Operator": "operator",
        }
    )
    for split in data.SPLITS:
        part = out[out["split"] == split][COLUMNS]
        part.to_csv(SPLITS_DIR / f"plane_check_{split}.csv", index=False, lineterminator="\n")
    excluded = df[df["excluded_reason"].notna()]
    excluded[["path", "excluded_reason", "Plane", "Brain_plane", "Patient_num"]].to_csv(
        SPLITS_DIR / "plane_check_excluded.csv", index=False, lineterminator="\n"
    )

    patients_per_split = out.groupby("split")["patient"].nunique()
    assert out.groupby("patient")["split"].nunique().max() == 1, "a patient is in two splits"
    summary = {
        "generated_by": "scripts/build_plane_check_split.py",
        "dataset": "FETAL_PLANES_DB (Zenodo record 3904280, CC BY 4.0)",
        "images": len(df),
        "patients": int(df["Patient_num"].nunique()),
        "by_plane": df["Plane"].value_counts().to_dict(),
        "by_brain_plane": df.loc[brain, "Brain_plane"].value_counts().to_dict(),
        "by_machine": df["US_Machine"].value_counts().to_dict(),
        "excluded": {k: int(v) for k, v in excluded["excluded_reason"].value_counts().items()},
        "excluded_patients_overlapping_roboflow": sorted(overlap),
        "split": {
            split: {
                "patients": int(patients_per_split.get(split, 0)),
                "brain_plane": int(((out["split"] == split) & (out["label"] == 1)).sum()),
                "other_image": int(((out["split"] == split) & (out["label"] == 0)).sum()),
            }
            for split in data.SPLITS
        },
        "image_sizes": {
            f"{w}x{h}": n
            for (w, h), n in Counter(zip(df["width"], df["height"], strict=True)).most_common(8)
        },
        "distinct_image_sizes": len(set(sizes)),
    }
    write_json(REPORTS_DIR / "plane_check_data_summary.json", summary)
    for split, s in summary["split"].items():
        print(
            f"{split:5s}: {s['patients']:5d} patients, {s['brain_plane']:5d} brain-plane, {s['other_image']:5d} other"
        )
    print("excluded:", summary["excluded"])
    print("wrote data/splits/plane_check_*.csv and reports/plane_check_data_summary.json")


if __name__ == "__main__":
    main()
