"""Settings, from environment variables with safe defaults (no external services, ever)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # the repository, or the unpacked release folder


def _flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}


def _path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


def _default_model_dir() -> Path:
    dev = ROOT / "models" / "release"
    return dev if dev.is_dir() else ROOT / "models"


@dataclass
class Settings:
    model_dir: Path = field(default_factory=lambda: _path("FSC_MODEL_DIR", _default_model_dir()))
    reports_dir: Path = field(default_factory=lambda: _path("FSC_REPORTS_DIR", ROOT / "reports"))
    data_dir: Path = field(default_factory=lambda: _path("FSC_DATA_DIR", ROOT / "userdata"))
    samples_dir: Path = field(default_factory=lambda: _path("FSC_SAMPLES_DIR", ROOT / "samples"))
    static_dir: Path = field(
        default_factory=lambda: _path("FSC_STATIC_DIR", ROOT / "app" / "backend" / "static")
    )
    store_uploads: bool = field(default_factory=lambda: _flag("FSC_STORE_UPLOADS"))
    enable_docs: bool = field(default_factory=lambda: _flag("FSC_ENABLE_DOCS"))
    max_upload_mb: float = field(
        default_factory=lambda: float(os.environ.get("FSC_MAX_UPLOAD_MB", "20"))
    )
    threads: int = field(default_factory=lambda: int(os.environ.get("FSC_THREADS", "0")) or 4)
    report_cache_size: int = 64

    @property
    def db_path(self) -> Path:
        return self.data_dir / "audit.sqlite3"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"
