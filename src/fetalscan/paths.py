"""Project paths and cache locations.

This module must stay free of heavy imports: the runtime package shipped to
Preethi's laptop imports it too.
"""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent  # src/fetalscan -> repository root (dev checkout)

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SCAN_FIGURES_DIR = FIGURES_DIR / "scans"  # git-ignored: figures that show dataset images
MODELS_DIR = REPO_ROOT / "models"
CONFIGS_DIR = REPO_ROOT / "configs"
DOCS_DIR = REPO_ROOT / "docs"
CACHE_DIR = REPO_ROOT / ".cache"


def is_dev_checkout() -> bool:
    """True when running from the git repository rather than from the release package."""
    return (REPO_ROOT / "pyproject.toml").is_file()


def configure_caches() -> None:
    """Keep downloaded model weights in the repo's .cache/ folder instead of the user profile.

    C: on the development laptop has little free space, so timm / Hugging Face / torch.hub
    weights go under the repository (on E:). Only variables that are not already set are
    changed, and only in a development checkout. Must run before importing timm,
    huggingface_hub or torch.hub, which is why fetalscan/__init__.py calls it.
    """
    if not is_dev_checkout():
        return
    os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
    os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
