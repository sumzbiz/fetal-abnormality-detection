"""The FastAPI backend with tiny models: predict, report, decision, history and the audit log."""

import hashlib
import io

import pytest

pytest.importorskip("onnx")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from app.backend.main import create_app
from app.backend.settings import Settings
from tests.conftest import make_scan, png_bytes
from tests.tiny_models import write_tiny_models


def make_client(tmp_path, **overrides) -> TestClient:
    models = write_tiny_models(
        tmp_path / "models",
        plane_says_brain=overrides.pop("brain", True),
        plane_type=overrides.pop("plane_type", False),
    )
    settings = Settings(
        model_dir=models,
        reports_dir=tmp_path / "reports",
        data_dir=tmp_path / "data",
        samples_dir=tmp_path / "samples",
        static_dir=tmp_path / "static",
        threads=1,
        **overrides,
    )
    return TestClient(create_app(settings))


@pytest.fixture
def client(tmp_path):
    with make_client(tmp_path) as c:
        yield c


@pytest.fixture
def scan_png():
    img, _ = make_scan(seed=8)
    return png_bytes(img)


def predict(client, data: bytes, name: str = "scan.png"):
    return client.post("/api/predict", files={"file": (name, io.BytesIO(data), "image/png")})


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_version"] == "TEST-tiny-0"
    assert body["classes"][0]["folder"] == "normal"
    assert body["store_uploads"] is False


def test_predict_report_decision_history(client, scan_png, tmp_path):
    r = predict(client, scan_png)
    assert r.status_code == 200
    body = r.json()
    assert body["accepted"] is True
    assert len(body["top3"]) == 3
    assert body["suggestion"]["folder"] == body["top3"][0]["folder"]
    assert body["referral"]["headline"]
    for key in ("scan", "heatmap", "overlay"):
        assert body["images"][key].startswith("data:image/png;base64,")
    assert body["file"]["sha256"] == hashlib.sha256(scan_png).hexdigest()
    assert "suggests" in body["disclaimer"]

    pdf = client.get(f"/api/report/{body['id']}")
    assert pdf.status_code == 200
    assert pdf.headers["content-type"] == "application/pdf"
    from pypdf import PdfReader

    text = " ".join(page.extract_text() for page in PdfReader(io.BytesIO(pdf.content)).pages)
    assert "Model suggests" in text
    assert body["suggestion"]["display_name"] in text
    assert "Not a diagnostic device" in text
    assert "Signature" in text

    d = client.post(
        f"/api/predictions/{body['id']}/decision",
        json={"decision": "disagree", "clinician_name": "Dr <Test> & Co", "notes": "a < b"},
    )
    assert d.status_code == 200
    assert d.json()["clinician_decision"] == "disagree"
    pdf2 = client.get(f"/api/report/{body['id']}?download=true")
    assert "attachment" in pdf2.headers["content-disposition"]
    text2 = " ".join(p.extract_text() for p in PdfReader(io.BytesIO(pdf2.content)).pages)
    assert "Dr <Test> & Co" in text2 and "disagreed with the suggestion" in text2

    h = client.get("/api/history").json()
    assert h["stats"]["analyses"] == 1 and h["stats"]["decided"] == 1
    item = h["items"][0]
    assert item["file_sha256"] == hashlib.sha256(scan_png).hexdigest()
    assert item["report_available"] is True


def test_audit_log_keeps_the_hash_not_the_image(client, scan_png, tmp_path):
    predict(client, scan_png)
    db = (tmp_path / "data" / "audit.sqlite3").read_bytes()
    assert hashlib.sha256(scan_png).hexdigest().encode() in db
    assert b"\x89PNG" not in db
    assert not (tmp_path / "data" / "uploads").exists() or not any(
        (tmp_path / "data" / "uploads").iterdir()
    )


def test_uploads_are_stored_only_when_enabled(tmp_path, scan_png):
    with make_client(tmp_path, store_uploads=True) as c:
        predict(c, scan_png)
    stored = list((tmp_path / "data" / "uploads").iterdir())
    assert len(stored) == 1 and stored[0].read_bytes() == scan_png


def test_non_brain_plane_is_rejected(tmp_path, scan_png):
    with make_client(tmp_path, brain=False) as c:
        body = predict(c, scan_png).json()
        assert body["accepted"] is False
        assert "brain plane" in body["rejection_reason"]
        assert body["suggestion"] is None and body["referral"] is None
        assert c.get(f"/api/report/{body['id']}").status_code == 200


@pytest.mark.parametrize(
    ("data", "status"),
    [(b"", 422), (b"plain text, not an image", 415), (b"\x89PNG\r\n\x1a\nbroken", 422)],
)
def test_bad_uploads(client, data, status):
    assert predict(client, data).status_code == status


def test_upload_size_limit(tmp_path, scan_png):
    with make_client(tmp_path, max_upload_mb=0.01) as c:
        r = predict(c, scan_png)
    assert r.status_code == 413


def test_unknown_ids(client):
    assert client.get("/api/report/doesnotexist").status_code == 404
    r = client.post("/api/predictions/doesnotexist/decision", json={"decision": "agree"})
    assert r.status_code == 404
    r = client.post("/api/predictions/x/decision", json={"decision": "maybe"})
    assert r.status_code == 422


def test_docs_are_off_and_headers_set(client):
    assert client.get("/docs").status_code in (200, 404)  # 200 only as the SPA fallback page
    assert "swagger" not in client.get("/docs").text.lower()
    r = client.get("/api/health")
    assert r.headers["cache-control"] == "no-store"
    assert r.headers["x-content-type-options"] == "nosniff"


def test_models_missing_is_reported(tmp_path):
    settings = Settings(
        model_dir=tmp_path / "nothing",
        reports_dir=tmp_path,
        data_dir=tmp_path / "data",
        samples_dir=tmp_path,
        static_dir=tmp_path / "static",
    )
    with TestClient(create_app(settings)) as c:
        assert c.get("/api/health").json()["status"] == "models_missing"
        img, _ = make_scan(seed=1)
        assert predict(c, png_bytes(img)).status_code == 503


def _pdf_text(content: bytes) -> str:
    from pypdf import PdfReader

    return " ".join(page.extract_text() for page in PdfReader(io.BytesIO(content)).pages)


def test_plane_type_in_response_history_and_report(tmp_path, scan_png):
    with make_client(tmp_path, plane_type=True) as client:
        assert client.get("/api/health").json()["plane_type_version"] == "TEST-planetype-0"
        body = predict(client, scan_png).json()
        assert body["plane_type"][0]["display_name"] == "Trans-ventricular"
        folders = [p["folder"] for p in body["plane_type"]]
        assert folders == ["trans_ventricular", "trans_cerebellar", "trans_thalamic"]
        assert body["model"]["plane_type_version"] == "TEST-planetype-0"
        item = client.get("/api/history").json()["items"][0]
        assert item["plane_type"] == "Trans-ventricular"
        assert item["plane_type_probability"] == pytest.approx(body["plane_type"][0]["probability"])
        assert item["plane_type_model_version"] == "TEST-planetype-0"
        text = _pdf_text(client.get(f"/api/report/{body['id']}").content)
        assert "Plane type Trans-ventricular (54%, model)" in text


def test_without_a_plane_type_model(client, scan_png):
    assert client.get("/api/health").json()["plane_type_version"] is None
    body = predict(client, scan_png).json()
    assert body["plane_type"] is None
    assert client.get("/api/history").json()["items"][0]["plane_type"] is None


def test_step_pictures_in_response(tmp_path, scan_png):
    for brain in (True, False):
        with make_client(tmp_path / str(brain), brain=brain) as client:
            body = predict(client, scan_png).json()
            assert body["accepted"] is brain
            images = body["pipeline"]["images"]
            assert set(images) == {"original", "found", "model_input"}
            assert all(v.startswith("data:image/jpeg;base64,") for v in images.values())
            assert body["pipeline"]["stats"]["model_input_size"] == 224


def test_report_with_patient_details_is_printed_not_stored(client, scan_png, tmp_path):
    pid = predict(client, scan_png).json()["id"]
    details = {
        "patient_reference": "TEST-REF-7781",
        "gestational_age": "21+4 weeks",
        "scan_date": "2026-12-20",
        "sonographer": "  ",
    }
    r = client.post(f"/api/report/{pid}?download=true", json=details)
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.headers["cache-control"] == "no-store"
    assert "attachment" in r.headers["content-disposition"]
    text = _pdf_text(r.content)
    assert "TEST-REF-7781" in text and "21+4 weeks" in text and "2026-12-20" in text
    # not stored anywhere: a plain report and the audit log do not have them
    assert "TEST-REF-7781" not in _pdf_text(client.get(f"/api/report/{pid}").content)
    assert b"TEST-REF-7781" not in (tmp_path / "data" / "audit.sqlite3").read_bytes()
    # limits and unknown ids
    too_long = client.post(f"/api/report/{pid}", json={"patient_reference": "x" * 61})
    assert too_long.status_code == 422
    assert client.post("/api/report/nope", json={}).status_code == 404


def test_older_audit_logs_gain_the_new_columns(tmp_path, scan_png):
    import sqlite3

    from app.backend.audit import ADDED_COLUMNS, SCHEMA

    data = tmp_path / "data"
    data.mkdir()
    old_schema = "\n".join(
        line for line in SCHEMA.splitlines() if not any(c in line for c in ADDED_COLUMNS)
    )
    with sqlite3.connect(data / "audit.sqlite3") as db:
        db.executescript(old_schema)
        db.execute(
            "INSERT INTO predictions (id, created_at, file_sha256, accepted) VALUES (?, ?, ?, ?)",
            ("old1", "2026-01-01T00:00:00", "ab" * 32, 1),
        )
    with make_client(tmp_path) as client:
        predict(client, scan_png)
        items = client.get("/api/history").json()["items"]
        assert {i["id"] for i in items} >= {"old1"} and len(items) == 2
    with sqlite3.connect(data / "audit.sqlite3") as db:
        cols = {row[1] for row in db.execute("PRAGMA table_info(predictions)")}
    assert set(ADDED_COLUMNS) <= cols
