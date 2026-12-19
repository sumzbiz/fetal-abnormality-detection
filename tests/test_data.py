"""Tests for fetalscan.data: name parsing, grouping and the split rules (synthetic inputs only)."""

from __future__ import annotations

import pytest

from fetalscan import data

RF = ".rf.0123456789abcdef0123456789abcdef.jpg"


@pytest.mark.parametrize(
    ("filename", "source", "aug"),
    [
        (f"Copy-of-m-magna-29c_aug_3_png_jpg{RF}", "Copy-of-m-magna-29c", 3),
        (f"Copy-of-m-magna-29c_png_jpg{RF}", "Copy-of-m-magna-29c", None),
        (f"Patient00709_Plane3_2_of_3_aug_0_png_jpg{RF}", "Patient00709_Plane3_2_of_3", 0),
        (f"Copy-of-arachnoid-cyst35a-image_jpg_jpg{RF}", "Copy-of-arachnoid-cyst35a-image", None),
    ],
)
def test_parse_roboflow_name(filename, source, aug):
    name = data.parse_roboflow_name(filename)
    assert (name.source, name.aug_index) == (source, aug)
    assert ".rf." not in name.original


@pytest.mark.parametrize(
    ("source", "key"),
    [
        ("Patient00709_Plane3_2_of_3", "patient:00709"),
        ("Copy-of-encephalocele-3-23b", "case:X:23"),
        ("Copy-of-encephalocele1-23a", "case:X:23"),
        ("Copy-of-encephalocele33f-image", "case:X:33"),
        ("Copy-of-vein-of-galen-40b2", "case:X:40"),
        ("Copy-of-mild-ventriculomegaly-18b-1-", "case:X:18"),
        ("Copy-of-arachnoid-cyst-37a-", "case:X:37"),
        ("Copy-of-hydracenphay_15j", "case:X:15"),
        ("Copy-of-moderate-ventriculomegaly-26", "case:X:26"),
        ("Copy-of-polencephaly24a", "case:X:24"),
        ("Copy-of-mild-ventriculomegaly", "source:Copy-of-mild-ventriculomegaly"),
    ],
)
def test_case_key(source, key):
    assert data.case_key("X", source) == key


def test_union_find_keeps_smallest_representative():
    uf = data.UnionFind(["d", "b", "c", "a"])
    uf.union("d", "c")
    uf.union("c", "a")
    assert uf.find("d") == "a"
    assert uf.sets() == {"a": ["a", "c", "d"], "b": ["b"]}


def test_near_duplicate_pairs_counts_mirrored_copies():
    base = 0x0F0F_0F0F_0F0F_0F0F
    hashes = [base, base ^ 0b111, 0xFFFF_0000_FFFF_0000, 0x1234_5678_9ABC_DEF0]
    mirrored = [0, 0, 0x1234_5678_9ABC_DEF0 ^ 0b1, 0]  # file 3 is a mirror image of file 2
    pairs = data.near_duplicate_pairs(hashes, mirrored, threshold=3)
    assert (0, 1, 3) in pairs
    assert any(i == 2 and j == 3 for i, j, _ in pairs)
    assert all(d <= 3 for *_, d in pairs)


def test_group_sources_merges_cases_and_flags_label_conflicts():
    class_of = {
        "Copy-of-a-20a": "a",
        "Copy-of-a-20b": "a",  # same class and number as 20a: same case
        "Copy-of-a-31a": "a",
        "Copy-of-b-20c": "b",
        "Copy-of-a-20c": "a",  # same picture as Copy-of-b-20c, filed under a second class
    }
    g = data.group_sources(class_of, [("Copy-of-a-20c", "Copy-of-b-20c")])
    assert g.group_of["Copy-of-a-20a"] == g.group_of["Copy-of-a-20b"] == g.group_of["Copy-of-b-20c"]
    assert g.group_of["Copy-of-a-31a"] != g.group_of["Copy-of-a-20a"]
    assert g.image_of["Copy-of-a-20c"] == g.image_of["Copy-of-b-20c"]
    assert g.conflicts == {"Copy-of-a-20c", "Copy-of-b-20c"}


def _split_counts(assignment, group_sizes, cls):
    counts = dict.fromkeys(data.SPLITS, 0)
    for g, sizes in group_sizes.items():
        if sizes.get(cls):
            counts[assignment[g]] += 1
    return counts


def test_assign_splits_small_class_rules():
    group_sizes = {
        "one": {"rare": 4},
        "two-a": {"pair": 3},
        "two-b": {"pair": 1},
        **{f"many-{i}": {"common": 1 + i % 3} for i in range(12)},
    }
    a = data.assign_splits(group_sizes, seed=0)
    assert set(a) == set(group_sizes)
    assert a["one"] == "train"
    assert (a["two-a"], a["two-b"]) == ("train", "test")
    assert all(n >= 1 for n in _split_counts(a, group_sizes, "common").values())


def test_assign_splits_is_deterministic_and_close_to_ratios():
    group_sizes = {f"p{i:02d}": {"normal": 1 + (i * 7) % 5} for i in range(40)}
    a = data.assign_splits(group_sizes, seed=42)
    assert a == data.assign_splits(group_sizes, seed=42)
    total = sum(s["normal"] for s in group_sizes.values())
    share = {
        s: sum(v["normal"] for g, v in group_sizes.items() if a[g] == s) / total
        for s in data.SPLITS
    }
    assert share["train"] == pytest.approx(0.70, abs=0.05)
    assert share["val"] == pytest.approx(0.15, abs=0.05)
    assert share["test"] == pytest.approx(0.15, abs=0.05)


def test_assign_splits_multi_class_group_stays_whole():
    group_sizes = {"shared": {"a": 1, "b": 1}, "a2": {"a": 2}, "a3": {"a": 1}, "b2": {"b": 2}}
    a = data.assign_splits(group_sizes, seed=1)
    assert set(a.values()) <= set(data.SPLITS)
    assert len(a) == len(group_sizes)  # every group gets exactly one split


def test_assign_splits_rejects_bad_ratios():
    with pytest.raises(ValueError):
        data.assign_splits({"g": {"c": 1}}, ratios=(0.5, 0.2, 0.2))
