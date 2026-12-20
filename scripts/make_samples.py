"""Copy a few held-out test images into samples/ for the app's sample tray (demo use only).

Rule, fixed before looking at any prediction: the two normal test pictures and five of the
abnormal classes present in the test set are drawn with seed 0, plus one FETAL_PLANES_DB test
image of the fetal abdomen to show the plane check rejecting a non-brain view. For each picture
the first file without an "_aug_" suffix is used (the least altered copy). Files are copied
byte for byte and renamed neutrally, so the file name does not give the class away.

samples/ is git-ignored; both datasets are CC BY 4.0, so samples/ATTRIBUTION.txt goes with them.

Usage: uv run python scripts/make_samples.py
"""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd

from fetalscan.io_utils import read_yaml, write_json, write_text
from fetalscan.paths import CONFIGS_DIR, REPO_ROOT, SPLITS_DIR

OUT = REPO_ROOT / "samples"
SEED = 0
N_NORMAL = 2
N_ABNORMAL = 5

ATTRIBUTION = """Sample images for the FetalScan Check demo

Ultrasound images test-scan-01 to test-scan-07 come from the test split of
"Fetal Brain Abnormalities Ultrasound", Roboflow Universe (workspace hritwik-trivedi-gkgrv),
https://universe.roboflow.com/hritwik-trivedi-gkgrv/fetal-brain-abnormalities-ultrasound
licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

The non-brain image comes from FETAL_PLANES_DB (Burgos-Artizzu et al., Scientific Reports 10,
10200, 2020; Zenodo doi:10.5281/zenodo.3904280), licensed under CC BY 4.0.

The images are unchanged; only the file names were changed. They are for demonstration and
teaching, not for clinical use.
"""


def least_altered(files: pd.DataFrame) -> pd.Series:
    files = files.sort_values("path")
    plain = files[~files["path"].str.contains("_aug_")]
    return (plain if len(plain) else files).iloc[0]


def main() -> None:
    cfg = read_yaml(CONFIGS_DIR / "data.yaml")
    names = dict(cfg["classes"])
    test = pd.read_csv(SPLITS_DIR / "test.csv")
    rng = np.random.default_rng(SEED)

    pictures = test.groupby("image_id").first().reset_index()
    normal = pictures[pictures["class_name"] == "normal"]["image_id"].sort_values().to_numpy()
    chosen = list(rng.choice(normal, size=N_NORMAL, replace=False))
    abnormal_classes = sorted(set(pictures["class_name"]) - {"normal"}, key=list(names).index)
    for cls in rng.choice(abnormal_classes, size=N_ABNORMAL, replace=False):
        ids = pictures[pictures["class_name"] == cls]["image_id"].sort_values().to_numpy()
        chosen.append(rng.choice(ids))

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    samples = []
    for i, image_id in enumerate(chosen, start=1):
        row = least_altered(test[test["image_id"] == image_id])
        src = REPO_ROOT / row["path"]
        name = f"test-scan-{i:02d}{src.suffix.lower()}"
        shutil.copyfile(src, OUT / name)
        samples.append(
            {
                "file": name,
                "label": names[row["class_name"]],
                "kind": "brain",
                "note": "held-out test image; the label is the dataset's",
                "source": "Fetal Brain Abnormalities Ultrasound (Roboflow Universe), CC BY 4.0",
            }
        )

    planes = pd.read_csv(SPLITS_DIR / "plane_check_test.csv")
    abdomen = planes[planes["plane"] == "Fetal abdomen"].sort_values("path")
    row = abdomen.iloc[int(rng.integers(len(abdomen)))]
    src = REPO_ROOT / row["path"]
    name = f"non-brain-01{src.suffix.lower()}"
    shutil.copyfile(src, OUT / name)
    samples.append(
        {
            "file": name,
            "label": "Abdomen (not a brain view)",
            "kind": "other",
            "note": "should be rejected by the plane check",
            "source": "FETAL_PLANES_DB (Zenodo 3904280), CC BY 4.0",
        }
    )

    write_text(OUT / "ATTRIBUTION.txt", ATTRIBUTION)
    write_json(
        OUT / "samples.json",
        {
            "produced_by": "scripts/make_samples.py",
            "rule": __doc__.split("\n\n")[1].replace("\n", " "),
            "samples": samples,
        },
    )
    for s in samples:
        print(f"{s['file']:22s} {s['label']}")


if __name__ == "__main__":
    main()
