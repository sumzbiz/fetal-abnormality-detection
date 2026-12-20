"""The audit log: one SQLite row per analysis, holding the file's SHA-256 but never the image."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    file_name TEXT,
    file_sha256 TEXT NOT NULL,
    file_format TEXT,
    file_size INTEGER,
    accepted INTEGER NOT NULL,
    rejection_reason TEXT,
    plane_brain_probability REAL,
    top_class TEXT,
    top_display_name TEXT,
    top_probability REAL,
    top3_json TEXT,
    referred INTEGER,
    referral_reason TEXT,
    model_version TEXT,
    plane_model_version TEXT,
    timings_json TEXT,
    plane_type TEXT,
    plane_type_probability REAL,
    plane_type_model_version TEXT,
    clinician_decision TEXT,
    clinician_name TEXT,
    clinician_notes TEXT,
    decided_at TEXT
);
CREATE INDEX IF NOT EXISTS predictions_created ON predictions (created_at);
"""

DECISIONS = {"agree", "disagree", "uncertain"}
# Columns added after the first release; older audit logs get them on start-up.
ADDED_COLUMNS = {
    "plane_type": "TEXT",
    "plane_type_probability": "REAL",
    "plane_type_model_version": "TEXT",
}


class AuditLog:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        with self._connect() as db:
            db.executescript(SCHEMA)
            have = {r["name"] for r in db.execute("PRAGMA table_info(predictions)")}
            for name, kind in ADDED_COLUMNS.items():
                if name not in have:
                    db.execute(f"ALTER TABLE predictions ADD COLUMN {name} {kind}")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def record(self, row: dict) -> None:
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        with self._lock, self._connect() as db:
            db.execute(f"INSERT INTO predictions ({cols}) VALUES ({marks})", list(row.values()))

    def set_decision(self, prediction_id: str, decision: str, name: str | None, notes: str | None):
        if decision not in DECISIONS:
            raise ValueError(f"decision must be one of {sorted(DECISIONS)}")
        with self._lock, self._connect() as db:
            cur = db.execute(
                "UPDATE predictions SET clinician_decision = ?, clinician_name = ?, "
                "clinician_notes = ?, decided_at = ? WHERE id = ?",
                (
                    decision,
                    name,
                    notes,
                    datetime.now().astimezone().isoformat(timespec="seconds"),
                    prediction_id,
                ),
            )
            if cur.rowcount == 0:
                return None
        return self.get(prediction_id)

    def get(self, prediction_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM predictions WHERE id = ?", (prediction_id,)).fetchone()
        return _clean(row) if row else None

    def recent(self, limit: int = 50) -> list[dict]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM predictions ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_clean(r) for r in rows]

    def stats(self) -> dict:
        with self._connect() as db:
            total, accepted, referred, decided = db.execute(
                "SELECT COUNT(*), COALESCE(SUM(accepted), 0), COALESCE(SUM(referred), 0), "
                "COUNT(clinician_decision) FROM predictions"
            ).fetchone()
        return {"analyses": total, "accepted": accepted, "referred": referred, "decided": decided}


def _clean(row: sqlite3.Row) -> dict:
    d = dict(row)
    for key in ("top3_json", "timings_json"):
        raw = d.pop(key, None)
        d[key.removesuffix("_json")] = json.loads(raw) if raw else None
    d["accepted"] = bool(d["accepted"])
    d["referred"] = None if d["referred"] is None else bool(d["referred"])
    return d
