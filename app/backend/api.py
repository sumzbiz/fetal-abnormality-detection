"""HTTP routes under /api."""

from __future__ import annotations

import os
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from app.backend.service import ModelsMissing, Service
from fetalscan.preprocess import UnsupportedImageError, sniff_format

router = APIRouter(prefix="/api")
ALLOWED = {"jpeg", "png", "dicom", "bmp", "tiff", "webp"}


def service(request: Request) -> Service:
    return request.app.state.service


@router.get("/health")
def health(request: Request) -> dict:
    svc = service(request)
    if not svc.models_present():
        return {
            "status": "models_missing",
            "model_dir": str(svc.settings.model_dir),
            "pid": os.getpid(),  # lets stop.bat end exactly this process
        }
    v = svc.version()
    p = svc.pipeline
    return {
        "status": "ok",
        **v,
        "classes": p.classes,
        "store_uploads": svc.settings.store_uploads,
        "max_upload_mb": svc.settings.max_upload_mb,
        "pid": os.getpid(),
    }


@router.post("/predict")
async def predict(request: Request, file: Annotated[UploadFile, File()]) -> dict:
    svc = service(request)
    limit = int(svc.settings.max_upload_mb * 1024 * 1024)
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit + 1024 * 64:
        raise HTTPException(413, f"The file is larger than {svc.settings.max_upload_mb:g} MB.")
    chunks, size = [], 0
    while chunk := await file.read(1 << 20):
        size += len(chunk)
        if size > limit:
            raise HTTPException(413, f"The file is larger than {svc.settings.max_upload_mb:g} MB.")
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(422, "The file is empty.")
    if sniff_format(data) not in ALLOWED:
        raise HTTPException(415, "Unsupported file type. Upload a JPEG, PNG or DICOM image.")
    try:
        return svc.analyse(data, file.filename)
    except UnsupportedImageError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ModelsMissing as exc:
        raise HTTPException(503, str(exc)) from exc


def _pdf_response(pdf: bytes | None, prediction_id: str, download: bool) -> Response:
    if pdf is None:
        raise HTTPException(404, "No analysis with this id.")
    disposition = "attachment" if download else "inline"
    return Response(
        pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'{disposition}; filename="fetalscan-report-{prediction_id}.pdf"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/report/{prediction_id}")
def report(request: Request, prediction_id: str, download: bool = False) -> Response:
    return _pdf_response(service(request).report_pdf(prediction_id), prediction_id, download)


class ReportDetails(BaseModel):
    """Optional patient details, printed on the report and never stored."""

    patient_reference: str | None = Field(default=None, max_length=60)
    gestational_age: str | None = Field(default=None, max_length=24)
    scan_date: str | None = Field(default=None, max_length=24)
    sonographer: str | None = Field(default=None, max_length=80)


@router.post("/report/{prediction_id}")
def report_with_details(
    request: Request, prediction_id: str, body: ReportDetails, download: bool = False
) -> Response:
    details = {k: v.strip() for k, v in body.model_dump().items() if v and v.strip()}
    pdf = service(request).report_pdf(prediction_id, details)
    return _pdf_response(pdf, prediction_id, download)


class Decision(BaseModel):
    decision: str = Field(pattern="^(agree|disagree|uncertain)$")
    clinician_name: str | None = Field(default=None, max_length=120)
    notes: str | None = Field(default=None, max_length=2000)


@router.post("/predictions/{prediction_id}/decision")
def decide(request: Request, prediction_id: str, body: Decision) -> dict:
    row = service(request).decide(prediction_id, body.decision, body.clinician_name, body.notes)
    if row is None:
        raise HTTPException(404, "No analysis with this id.")
    return row


@router.get("/history")
def history(request: Request, limit: int = Query(50, ge=1, le=500)) -> dict:
    return service(request).history(limit)


@router.get("/model-info")
def model_info(request: Request) -> dict:
    return service(request).model_info()


@router.get("/samples")
def samples(request: Request) -> dict:
    return {"samples": service(request).samples()}


@router.get("/samples/{name}")
def sample_file(request: Request, name: str) -> FileResponse:
    path = service(request).sample_path(name)
    if path is None:
        raise HTTPException(404, "No such sample.")
    return FileResponse(path)
