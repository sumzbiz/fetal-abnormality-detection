"""Indexing, de-duplication and splitting of the image datasets.

Nothing here imports torch, so the data pipeline can run, and be tested, without the training stack.

Words used in this module:

* **file**: one image file in the Roboflow export.
* **source**: the image a file was made from. The uploader added several augmented copies of each
  source (``..._aug_3...``), and Roboflow appended ``.rf.<hash>`` to every file name.
* **image**: a source after merging sources that are the same picture under different names
  (identical bytes, near-identical perceptual hash, or confirmed by eye).
* **case**: the unit that is kept inside one split, so that no patient or case is in two splits.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

_RF_SUFFIX = re.compile(r"\.rf\.[0-9a-f]{32}$")  # added by Roboflow to every exported file
_AUG = re.compile(r"_aug_(\d+)")  # the uploader's augmented copies
_EXT_TAG = re.compile(r"_(?:png|jpe?g)_jpg$")  # Roboflow folds the original extension into the name
_PATIENT = re.compile(r"^Patient(\d{5})_Plane\d+_\d+_of_\d+$")  # FETAL_PLANES_DB naming
_TRAILING = re.compile(r"(?:-image|-1-|-)+$")  # "-image", copy markers "-1-", stray dashes
_CASE_NUMBER = re.compile(r"(\d+)[a-z]?\d*$")  # "...-17a", "..._32a", "...-40b2", "...-26"


@dataclass(frozen=True)
class RoboflowName:
    """The parts of a Roboflow export file name."""

    original: str  # the uploaded file name, without Roboflow's ".rf.<hash>" and the extension
    source: str  # the source image the file was made from
    aug_index: int | None  # the uploader's augmentation number, None for an un-suffixed copy


def parse_roboflow_name(filename: str) -> RoboflowName:
    """Split an exported file name into the uploaded name and its source image.

    >>> parse_roboflow_name("Copy-of-m-magna-29c_aug_3_png_jpg.rf.0123456789abcdef0123456789abcdef.jpg")
    RoboflowName(original='Copy-of-m-magna-29c_aug_3_png_jpg', source='Copy-of-m-magna-29c', aug_index=3)
    """
    original = _RF_SUFFIX.sub("", Path(filename).stem)
    match = _AUG.search(original)
    source = _EXT_TAG.sub("", _AUG.sub("", original))
    return RoboflowName(original, source, int(match.group(1)) if match else None)


def case_key(class_name: str, source: str) -> str:
    """Return the key of the case (patient) that a source image belongs to.

    * FETAL_PLANES_DB names carry the patient number: ``Patient00709_Plane3_2_of_3`` belongs to
      ``patient:00709``.
    * The anomaly images are named ``Copy-of-<class>-<number><letter>``. Images of one class that
      share the number look like frames of one case, so they form one case,
      ``case:<class>:<number>``. The number may be a case number or a gestational week; either way,
      grouping on it can only make the split stricter.
    * A name without a number is a case of its own.
    """
    match = _PATIENT.match(source)
    if match:
        return f"patient:{match.group(1)}"
    stem = _TRAILING.sub("", source.removeprefix("Copy-of-"))
    match = _CASE_NUMBER.search(stem)
    if match:
        return f"case:{class_name}:{int(match.group(1))}"
    return f"source:{source}"


@dataclass(frozen=True)
class ImageRecord:
    """One file of a class-folder export (``<split>/<class>/<file>``)."""

    path: str  # relative to the export root, with forward slashes
    export_split: str  # the split the file is in in the export (Roboflow: train, valid, test)
    class_name: str  # the folder name
    original: str
    source: str
    aug_index: int | None


def index_class_folders(root: Path) -> list[ImageRecord]:
    """List every image of an export laid out as ``<split>/<class>/<file>``, sorted by path."""
    records = []
    for path in sorted(root.glob("*/*/*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            continue
        name = parse_roboflow_name(path.name)
        records.append(
            ImageRecord(
                path=path.relative_to(root).as_posix(),
                export_split=path.parts[-3],
                class_name=path.parts[-2],
                original=name.original,
                source=name.source,
                aug_index=name.aug_index,
            )
        )
    return records


def file_md5(path: Path) -> str:
    """MD5 of the file's bytes (used to find exact copies, not for security)."""
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def perceptual_hashes(path: Path) -> tuple[int, int]:
    """64-bit pHash of the image and of its mirror image, as integers."""
    import imagehash
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        image = image.convert("L")
        plain = int(str(imagehash.phash(image)), 16)
        mirrored = int(str(imagehash.phash(ImageOps.mirror(image))), 16)
    return plain, mirrored


def near_duplicate_pairs(
    hashes: Sequence[int], mirrored: Sequence[int], threshold: int
) -> list[tuple[int, int, int]]:
    """Index pairs ``(i, j, distance)``, ``i < j``, whose pHash distance is at most ``threshold``.

    The distance is the smaller of the plain and the mirrored comparison, so a flipped copy counts
    as a near duplicate too.
    """
    h = np.asarray(hashes, dtype=np.uint64)
    m = np.asarray(mirrored, dtype=np.uint64)
    plain = np.bitwise_count(h[:, None] ^ h[None, :])
    flipped = np.bitwise_count(h[:, None] ^ m[None, :])
    distance = np.minimum(plain, np.minimum(flipped, flipped.T))
    i, j = np.nonzero(np.triu(distance <= threshold, k=1))
    return [(int(a), int(b), int(distance[a, b])) for a, b in zip(i, j, strict=True)]


class UnionFind:
    """Disjoint sets over hashable items. The representative of a set is its smallest item."""

    def __init__(self, items: Iterable[Hashable] = ()) -> None:
        self._parent: dict[Hashable, Hashable] = {item: item for item in items}

    def add(self, item: Hashable) -> None:
        self._parent.setdefault(item, item)

    def find(self, item: Hashable) -> Hashable:
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:  # path compression
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, a: Hashable, b: Hashable) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return
        if root_b < root_a:  # type: ignore[operator]
            root_a, root_b = root_b, root_a
        self._parent[root_b] = root_a

    def sets(self) -> dict[Hashable, list[Hashable]]:
        """Representative -> sorted members."""
        out: dict[Hashable, list[Hashable]] = defaultdict(list)
        for item in self._parent:
            out[self.find(item)].append(item)
        return {root: sorted(members) for root, members in sorted(out.items())}  # type: ignore[type-var]


@dataclass
class Grouping:
    """Result of :func:`group_sources`, keyed by source name."""

    image_of: dict[str, str]  # source -> image id (the smallest source name of its image)
    group_of: dict[str, str]  # source -> case group id (the smallest case key in the group)
    conflicts: set[str]  # sources whose image is filed under more than one class


def group_sources(
    class_of: Mapping[str, str],
    duplicate_links: Iterable[tuple[str, str]],
) -> Grouping:
    """Merge sources into images and images into case groups.

    ``class_of`` maps each source to its class folder. ``duplicate_links`` are pairs of sources that
    show the same picture (identical bytes, near-identical pHash or confirmed by eye).

    * An *image* is a set of sources joined by duplicate links.
    * A *case group* joins images that share a case key (:func:`case_key`) or a duplicate link.
    * An image whose sources carry different classes is a label conflict: all its sources are
      listed in ``conflicts`` so that the caller can leave them out.
    """
    images = UnionFind(class_of)
    for a, b in duplicate_links:
        images.union(a, b)

    groups = UnionFind(case_key(c, s) for s, c in class_of.items())
    for a, b in duplicate_links:
        groups.union(case_key(class_of[a], a), case_key(class_of[b], b))

    conflicts: set[str] = set()
    for members in images.sets().values():
        if len({class_of[s] for s in members}) > 1:
            conflicts.update(members)  # type: ignore[arg-type]

    return Grouping(
        image_of={s: str(images.find(s)) for s in class_of},
        group_of={s: str(groups.find(case_key(c, s))) for s, c in class_of.items()},
        conflicts=conflicts,
    )


def assign_splits(
    group_sizes: Mapping[str, Mapping[str, int]],
    ratios: Sequence[float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, str]:
    """Assign whole case groups to train, val and test, stratified by class.

    ``group_sizes[group][class]`` is the number of images of that class in the group. Classes are
    handled from the one with the fewest groups to the one with the most, so rare classes are
    placed first. Within a class:

    * 1 group: train.
    * 2 groups: the larger to train, the other to test (this class has no validation image).
    * 3 or more groups: the largest to train, then one group each to test and val (the group whose
      size is closest to the split's target), then each remaining group, largest first, to the
      split furthest below its target.

    Targets are ``ratio * images of the class``. Ties are broken by a shuffle fixed by ``seed``.
    """
    if len(ratios) != len(SPLITS) or abs(sum(ratios) - 1) > 1e-9:
        raise ValueError(f"ratios must be {len(SPLITS)} numbers that sum to 1, got {ratios}")
    order = sorted(group_sizes)
    np.random.default_rng(seed).shuffle(order)
    rank = {g: i for i, g in enumerate(order)}

    groups_of_class: dict[str, list[str]] = defaultdict(list)
    for group, sizes in group_sizes.items():
        for cls, n in sizes.items():
            if n > 0:
                groups_of_class[cls].append(group)

    assignment: dict[str, str] = {}
    for cls in sorted(groups_of_class, key=lambda c: (len(groups_of_class[c]), c)):
        size = {g: group_sizes[g][cls] for g in groups_of_class[cls]}
        total = sum(size.values())
        target = {s: r * total for s, r in zip(SPLITS, ratios, strict=True)}
        have = dict.fromkeys(SPLITS, 0)
        count = dict.fromkeys(SPLITS, 0)
        for g, split in assignment.items():
            if g in size:  # placed earlier, while a rarer class was handled
                have[split] += size[g]
                count[split] += 1
        pending = sorted(
            (g for g in size if g not in assignment), key=lambda g: (-size[g], rank[g])
        )

        decisions: list[tuple[str, str]] = []
        wanted = ["train", "test", "val"][: min(len(size), 3)]
        for split in wanted:
            if count[split] or not pending:
                continue
            if split == "train":
                choice = pending[0]
            else:
                choice = min(pending, key=lambda g, s=split: (abs(size[g] - target[s]), rank[g]))
            decisions.append((choice, split))
            pending.remove(choice)
            have[split] += size[choice]
            count[split] += 1
        for g in pending:
            split = max(SPLITS, key=lambda s: (target[s] - have[s], -SPLITS.index(s)))
            decisions.append((g, split))
            have[split] += size[g]
            count[split] += 1
        assignment.update(decisions)
    return assignment
