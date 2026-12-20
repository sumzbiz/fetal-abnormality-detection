"""The application service: runs analyses, keeps recent results for reports, writes the audit log."""

from __future__ import annotations

import base64
import json
import threading
import uuid
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

from app.backend.audit import AuditLog
from app.backend.report_pdf import build_report
from app.backend.settings import Settings
from fetalscan import __version__
from fetalscan.inference import Analysis, Pipeline

DISCLAIMER = (
    "Research prototype for decision support. Not a diagnostic device. The model suggests; a "
    "qualified clinician decides."
)


class ModelsMissing(RuntimeError):
    pass


def _data_url(data: bytes, mime: str = "image/png") -> str | None:
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii") if data else None


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class Service:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.audit = AuditLog(settings.db_path)
        self._pipeline: Pipeline | None = None
        self._lock = threading.Lock()
        self._recent: OrderedDict[str, dict] = OrderedDict()

    # -- models ---------------------------------------------------------------------------
    def models_present(self) -> bool:
        d = self.settings.model_dir
        return all(
            (d / f).is_file()
            for f in ("classifier.onnx", "classifier.json", "plane_check.onnx", "plane_check.json")
        )

    @property
    def pipeline(self) -> Pipeline:
        if self._pipeline is None:
            with self._lock:
                if self._pipeline is None:
                    if not self.models_present():
                        raise ModelsMissing(f"Model files not found in {self.settings.model_dir}")
                    self._pipeline = Pipeline(
                        self.settings.model_dir, threads=self.settings.threads
                    )
        return self._pipeline

    def version(self) -> dict:
        p = self.pipeline
        summary = _read_json(self.settings.reports_dir / "data_summary.json") or {}
        splits = (summary.get("totals") or {}).get("split") or {}
        pictures = sum(v.get("images", 0) for v in splits.values()) or None
        per_class = summary.get("per_class") or {}
        single = sum(1 for c in per_class.values() if c.get("cases") == 1) if per_class else None
        return {
            "app_version": __version__,
            "model_version": p.meta["model_version"],
            "arch": p.meta["arch"],
            "arch_display_name": p.meta.get("arch_display_name", p.meta["arch"]),
            "plane_check_version": p.plane_meta["model_version"],
            "plane_type_version": (p.plane_type_meta or {}).get("model_version"),
            "plane_type_test_accuracy": (
                (_read_json(self.settings.reports_dir / "plane_type_test.json") or {}).get(
                    "accuracy"
                )
                if p.plane_type_meta
                else None
            ),
            "temperature": p.temperature,
            "referral_threshold": p.threshold,
            "plane_threshold": p.plane_threshold,
            "dataset_pictures": pictures,
            "single_case_classes": single,
        }

    # -- analysis -------------------------------------------------------------------------
    def analyse(self, data: bytes, file_name: str | None) -> dict:
        analysis = self.pipeline.analyse(data)
        pid = uuid.uuid4().hex[:12]
        created = datetime.now().astimezone().isoformat(timespec="seconds")
        version = self.version()
        top3 = [
            {"folder": c.folder, "display_name": c.display_name, "probability": c.probability}
            for c in analysis.scores[:3]
        ]
        record = {
            "id": pid,
            "created_at": created,
            "file_name": (file_name or "")[:200] or None,
            "file_sha256": analysis.sha256,
            "file_format": analysis.file_format,
            "file_size": len(data),
            "accepted": int(analysis.accepted),
            "rejection_reason": analysis.rejection_reason,
            "plane_brain_probability": analysis.plane_brain_probability,
            "top_class": analysis.top.folder if analysis.top else None,
            "top_display_name": analysis.top.display_name if analysis.top else None,
            "top_probability": analysis.top.probability if analysis.top else None,
            "top3_json": json.dumps(top3) if analysis.accepted else None,
            "referred": None if analysis.referral is None else int(analysis.referral.refer),
            "referral_reason": analysis.referral.reason if analysis.referral else None,
            "model_version": version["model_version"],
            "plane_model_version": version["plane_check_version"],
            "timings_json": json.dumps(analysis.timings_ms),
            "plane_type": analysis.plane_type[0].display_name if analysis.plane_type else None,
            "plane_type_probability": (
                analysis.plane_type[0].probability if analysis.plane_type else None
            ),
            "plane_type_model_version": (
                version["plane_type_version"] if analysis.plane_type else None
            ),
        }
        self.audit.record(record)
        if self.settings.store_uploads:
            self.settings.uploads_dir.mkdir(parents=True, exist_ok=True)
            suffix = {"jpeg": ".jpg", "png": ".png", "dicom": ".dcm"}.get(
                analysis.file_format, ".bin"
            )
            (self.settings.uploads_dir / f"{pid}{suffix}").write_bytes(data)
        self._remember(pid, analysis)
        return self._response(pid, created, file_name, len(data), analysis, version, top3)

    def _remember(self, pid: str, analysis: Analysis) -> None:
        self._recent[pid] = {"scan": analysis.image_png, "overlay": analysis.overlay_png}
        while len(self._recent) > self.settings.report_cache_size:
            self._recent.popitem(last=False)

    def _response(self, pid, created, file_name, size, a: Analysis, version, top3) -> dict:
        return {
            "id": pid,
            "created_at": created,
            "file": {"name": file_name, "size": size, "format": a.file_format, "sha256": a.sha256},
            "accepted": a.accepted,
            "rejection_reason": a.rejection_reason,
            "plane_check": {
                "brain_probability": a.plane_brain_probability,
                "threshold": version["plane_threshold"],
            },
            "suggestion": top3[0] if top3 else None,
            "top3": top3,
            "scores": [
                {"folder": c.folder, "display_name": c.display_name, "probability": c.probability}
                for c in a.scores
            ],
            "referral": a.referral.to_dict() if a.referral else None,
            "plane_type": [
                {"folder": p.folder, "display_name": p.display_name, "probability": p.probability}
                for p in a.plane_type
            ]
            or None,
            "pipeline": {
                "images": {k: _data_url(v, "image/jpeg") for k, v in a.stages.items()},
                "stats": a.stage_stats,
            }
            if a.stages
            else None,
            "images": {
                "scan": _data_url(a.image_png),
                "heatmap": _data_url(a.heatmap_png),
                "overlay": _data_url(a.overlay_png),
            },
            "explain": {"cam_inside_scan": a.cam_inside_scan},
            "timings_ms": a.timings_ms,
            "model": {
                "version": version["model_version"],
                "arch": version["arch"],
                "display_name": version["arch_display_name"],
                "temperature": version["temperature"],
                "referral_threshold": version["referral_threshold"],
                "plane_type_version": version["plane_type_version"],
            },
            "disclaimer": DISCLAIMER,
        }

    # -- reports, decisions, history ------------------------------------------------------------
    def report_pdf(self, pid: str, details: dict | None = None) -> bytes | None:
        """The PDF for one analysis. ``details`` (patient reference, gestational age, scan date,
        sonographer) are printed on this copy only and never stored."""
        record = self.audit.get(pid)
        if record is None:
            return None
        images = self._recent.get(pid, {})
        return build_report(record, images, self.version(), details)

    def decide(self, pid: str, decision: str, name: str | None, notes: str | None) -> dict | None:
        return self.audit.set_decision(pid, decision, name, notes)

    def history(self, limit: int) -> dict:
        rows = self.audit.recent(limit)
        for r in rows:
            r["report_available"] = r["id"] in self._recent
        return {"items": rows, "stats": self.audit.stats()}

    # -- model information for the UI (all numbers come from reports/*.json) -------------------
    def model_info(self) -> dict:
        r = self.settings.reports_dir
        return {
            "version": self.version() if self.models_present() else None,
            "test": _read_json(r / "test_metrics.json"),
            "validation": _read_json(r / "val_comparison.json"),
            "selection": _read_json(r / "selection.json"),
            "calibration": _read_json(r / "calibration.json"),
            "threshold": _read_json(r / "referral_threshold.json"),
            "plane_check": _read_json(r / "plane_check_val.json"),
            "plane_type_val": _read_json(r / "plane_type_val.json"),
            "plane_type_test": _read_json(r / "plane_type_test.json"),
            "latency": _read_json(r / "latency_candidates.json"),
            "dataset": _read_json(r / "data_summary.json"),
            "plane_dataset": _read_json(r / "plane_check_data_summary.json"),
        }

    # -- demo samples (only if a samples/ folder exists) ---------------------------------------
    def samples(self) -> list[dict]:
        index = _read_json(self.settings.samples_dir / "samples.json")
        if not index:
            return []
        return [
            s for s in index.get("samples", []) if (self.settings.samples_dir / s["file"]).is_file()
        ]

    def sample_path(self, name: str) -> Path | None:
        for s in self.samples():
            if s["file"] == name:
                return self.settings.samples_dir / s["file"]
        return None
