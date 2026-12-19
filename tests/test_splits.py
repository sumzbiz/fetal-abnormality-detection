"""Integrity checks on the committed split CSVs (file names and labels only, no images)."""

from __future__ import annotations

import csv
from collections import defaultdict

import pytest

from fetalscan.io_utils import read_yaml
from fetalscan.paths import CONFIGS_DIR, SPLITS_DIR

SPLITS = ("train", "val", "test")


def _rows(name: str) -> list[dict[str, str]]:
    path = SPLITS_DIR / name
    if not path.exists():
        pytest.skip(f"{name} has not been generated")
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.mark.parametrize("key", ["image_id", "group"])
def test_no_image_or_case_is_in_two_splits(key):
    splits = defaultdict(set)
    for r in _rows("roboflow_files.csv"):
        if r["split"] != "excluded":
            splits[r[key]].add(r["split"])
    assert splits
    assert all(len(s) == 1 for s in splits.values())


def test_split_files_match_the_index_and_labels_match_the_config():
    classes = list(read_yaml(CONFIGS_DIR / "data.yaml")["classes"])
    rows = _rows("roboflow_files.csv")
    for split in SPLITS:
        part = _rows(f"{split}.csv")
        assert {r["path"] for r in part} == {r["path"] for r in rows if r["split"] == split}
        assert all(classes[int(r["label"])] == r["class_name"] for r in part)


def test_pictures_with_two_labels_are_left_out():
    rows = _rows("roboflow_files.csv")
    classes_of_image = defaultdict(set)
    for r in rows:
        classes_of_image[r["image_id"]].add(r["class_name"])
    for r in rows:
        if len(classes_of_image[r["image_id"]]) > 1:
            assert r["split"] == "excluded"


def test_plane_check_patients_stay_in_one_split_and_skip_the_roboflow_patients():
    split_of = {}
    for split in SPLITS:
        for r in _rows(f"plane_check_{split}.csv"):
            assert split_of.setdefault(r["patient"], split) == split
    roboflow_patients = {
        int(r["source"][len("Patient") : len("Patient") + 5])
        for r in _rows("roboflow_files.csv")
        if r["class_name"] == "normal"
    }
    assert roboflow_patients
    assert not roboflow_patients & {int(p) for p in split_of}
