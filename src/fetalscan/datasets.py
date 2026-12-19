"""Torch datasets over the preprocessed cache, with training-only augmentation."""

from __future__ import annotations

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from fetalscan.paths import PROCESSED_DIR
from fetalscan.preprocess import to_model_input


def train_augmentation() -> A.Compose:
    """Small rotations, horizontal flips, brightness/contrast, speckle-like noise, slight
    scale/shift and aspect-ratio jitter (the Roboflow images were squeezed to a square, so the
    model should not depend on exact proportions). No vertical flips: anatomy has an up/down.
    """
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Affine(
                rotate=(-15, 15),
                scale={"x": (0.87, 1.13), "y": (0.87, 1.13)},
                translate_percent=(-0.06, 0.06),
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                p=0.8,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
            A.MultiplicativeNoise(
                multiplier=(0.85, 1.15), per_channel=False, elementwise=True, p=0.3
            ),
        ]
    )


class CachedImages(Dataset):
    """Rows of a preprocessed cache (``data/processed/<name>.npy``), opened lazily per worker."""

    def __init__(
        self,
        name: str,
        rows: np.ndarray,
        labels: np.ndarray,
        augment: A.Compose | None = None,
    ) -> None:
        self.name = name
        self.rows = np.asarray(rows, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.augment = augment
        self._images: np.ndarray | None = None

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_images"] = None  # each worker opens its own memory map
        return state

    @property
    def images(self) -> np.ndarray:
        if self._images is None:
            self._images = np.load(PROCESSED_DIR / f"{self.name}.npy", mmap_mode="r")
        return self._images

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, int]:
        img = np.array(self.images[self.rows[i]])
        if self.augment is not None:
            img = self.augment(image=img)["image"]
        return torch.from_numpy(to_model_input(img)), int(self.labels[i]), i
