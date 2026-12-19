"""Opening the preprocessed image cache written by scripts/preprocess_dataset.py (no torch)."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from fetalscan import preprocess as pp
from fetalscan.io_utils import read_json
from fetalscan.paths import PROCESSED_DIR, REPO_ROOT


def cache_fingerprint() -> str:
    """Changes whenever preprocess.py changes, so a stale cache is never used."""
    source = (REPO_ROOT / "src" / "fetalscan" / "preprocess.py").read_bytes()
    return hashlib.sha256(source.replace(b"\r\n", b"\n")).hexdigest()[:16]


def open_cache(name: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Return the cached images (read-only memory map) and their index table."""
    meta_path = PROCESSED_DIR / f"{name}.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No cache '{name}': run scripts/preprocess_dataset.py first.")
    meta = read_json(meta_path)
    if meta["fingerprint"] != cache_fingerprint() or meta["size"] != pp.OUTPUT_SIZE:
        raise RuntimeError(
            f"The '{name}' cache was made with different preprocessing code: rerun "
            "scripts/preprocess_dataset.py."
        )
    images = np.load(PROCESSED_DIR / f"{name}.npy", mmap_mode="r")
    index = pd.read_csv(PROCESSED_DIR / f"{name}_index.csv")
    if len(index) != len(images):
        raise RuntimeError(
            f"The '{name}' cache is incomplete: rerun scripts/preprocess_dataset.py."
        )
    return images, index
