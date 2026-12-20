"""The shipped analysis pipeline on ONNX Runtime (no torch).

decode -> colour check -> preprocess -> plane check -> classify (temperature-scaled) -> CAM ->
referral. The models and their settings live in a model folder:

- ``classifier.onnx`` (outputs ``logits`` and ``features``) and ``classifier.json`` (classes, head
  weights for the CAM, temperature, referral threshold, version, SHA-256);
- ``plane_check.onnx`` (output ``logits``: other, brain) and ``plane_check.json`` (threshold);
- optional: ``plane_type.onnx`` (output ``logits``: trans-thalamic, trans-ventricular,
  trans-cerebellar) and ``plane_type.json`` (classes, temperature). Without them the app works
  as before and simply does not name the plane.

Each analysis also returns small pictures of the preprocessing steps (the upload in greyscale,
what was found, the 224 x 224 model input) for the interface's step-by-step view.
"""

from __future__ import annotations

import hashlib
import io
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from fetalscan import cam as cam_utils
from fetalscan import preprocess as pp
from fetalscan.io_utils import read_json
from fetalscan.metrics import softmax
from fetalscan.referral import Referral, decide

COLOUR_FRACTION_LIMIT = 0.15  # more coloured pixels than this: a photo, not a grey ultrasound
DISPLAY_SIZE = 512
STAGE_SIZE = 448  # longer side of the step-by-step pictures


@dataclass
class ClassScore:
    index: int
    folder: str
    display_name: str
    probability: float


@dataclass
class PlaneScore:
    folder: str
    display_name: str
    probability: float


@dataclass
class Analysis:
    accepted: bool
    rejection_reason: str | None
    plane_brain_probability: float | None
    scores: list[ClassScore] = field(default_factory=list)  # all classes, highest first
    referral: Referral | None = None
    image_png: bytes = b""  # the preprocessed scan area (grey), DISPLAY_SIZE square
    heatmap_png: bytes = b""  # RGBA heatmap for the top class, same size
    overlay_png: bytes = b""  # heatmap blended onto the scan (for the PDF)
    cam_inside_scan: float | None = None
    plane_type: list[PlaneScore] = field(default_factory=list)  # highest first; empty: no model
    stages: dict[str, bytes] = field(default_factory=dict)  # JPEG: original, found, model_input
    stage_stats: dict[str, float] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    sha256: str = ""
    file_format: str = ""

    @property
    def top(self) -> ClassScore | None:
        return self.scores[0] if self.scores else None


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=False, compress_level=3)
    return buf.getvalue()


def _jpeg(arr: np.ndarray, quality: int = 88) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Pipeline:
    def __init__(self, model_dir: str | Path, threads: int | None = None) -> None:
        import onnxruntime as ort

        model_dir = Path(model_dir)
        self.meta = read_json(model_dir / "classifier.json")
        self.plane_meta = read_json(model_dir / "plane_check.json")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or min(4, os.cpu_count() or 1)
        opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        self.classifier = ort.InferenceSession(
            str(model_dir / "classifier.onnx"), opts, providers=providers
        )
        self.plane = ort.InferenceSession(
            str(model_dir / "plane_check.onnx"), opts, providers=providers
        )
        pt_onnx, pt_json = model_dir / "plane_type.onnx", model_dir / "plane_type.json"
        self.plane_type_meta = (
            read_json(pt_json) if pt_onnx.is_file() and pt_json.is_file() else None
        )
        self.plane_type = (
            ort.InferenceSession(str(pt_onnx), opts, providers=providers)
            if self.plane_type_meta
            else None
        )
        self.head_weight = np.asarray(self.meta["head"]["weight"], dtype=np.float32)
        self.classes = self.meta["classes"]
        self.temperature = float(self.meta.get("temperature", 1.0))
        self.threshold = float(self.meta.get("referral_threshold", 0.5))
        self.plane_threshold = float(self.plane_meta["threshold"])

    # The two model calls, also used directly by evaluation scripts on cached images.
    def plane_probability(self, x: np.ndarray) -> np.ndarray:
        logits = self.plane.run(["logits"], {"input": x})[0]
        return softmax(logits)[:, 1]

    def plane_type_probabilities(self, x: np.ndarray) -> np.ndarray:
        """Calibrated plane-type probabilities (rows: images); needs the optional model."""
        if self.plane_type is None or self.plane_type_meta is None:
            raise RuntimeError("No plane-type model in the model folder.")
        logits = self.plane_type.run(["logits"], {"input": x})[0]
        return softmax(logits, float(self.plane_type_meta.get("temperature", 1.0)))

    def classify(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits, features = self.classifier.run(["logits", "features"], {"input": x})
        return logits, features

    def analyse(self, data: bytes) -> Analysis:
        t: dict[str, float] = {}
        start = time.perf_counter()
        sha = hashlib.sha256(data).hexdigest()
        decoded = pp.decode_image(data)
        t["decode"] = time.perf_counter() - start

        colour_share = 0.0 if decoded.colour_mask is None else float(decoded.colour_mask.mean())
        if colour_share > COLOUR_FRACTION_LIMIT:
            return Analysis(
                False,
                f"This looks like a colour photo ({colour_share:.0%} coloured pixels), not a "
                "greyscale ultrasound image.",
                None,
                timings_ms=_ms(t),
                sha256=sha,
                file_format=decoded.fmt,
            )

        s = time.perf_counter()
        prep = pp.preprocess_decoded(decoded)
        x = pp.to_model_input(prep.image)[None]
        t["preprocess"] = time.perf_counter() - s

        stages, stage_stats = stage_images(decoded, prep)

        s = time.perf_counter()
        p_brain = float(self.plane_probability(x)[0])
        t["plane_check"] = time.perf_counter() - s
        display = self._display_image(prep)
        if p_brain < self.plane_threshold:
            return Analysis(
                False,
                "This does not look like an axial fetal brain plane, so it was not classified. "
                "Upload a trans-thalamic, trans-ventricular or trans-cerebellar view.",
                p_brain,
                image_png=_png(display),
                stages=stages,
                stage_stats=stage_stats,
                timings_ms=_ms(t),
                sha256=sha,
                file_format=decoded.fmt,
            )

        plane_type: list[PlaneScore] = []
        if self.plane_type is not None and self.plane_type_meta is not None:
            s = time.perf_counter()
            probs_pt = self.plane_type_probabilities(x)[0]
            folders = self.plane_type_meta["classes"]
            names = self.plane_type_meta["display_names"]
            plane_type = [
                PlaneScore(folders[i], names[i], float(probs_pt[i])) for i in np.argsort(-probs_pt)
            ]
            t["plane_type"] = time.perf_counter() - s

        s = time.perf_counter()
        logits, features = self.classify(x)
        probs = softmax(logits[0], self.temperature)
        t["classify"] = time.perf_counter() - s

        s = time.perf_counter()
        order = np.argsort(-probs)
        scores = [
            ClassScore(
                int(i), self.classes[i]["folder"], self.classes[i]["display_name"], float(probs[i])
            )
            for i in order
        ]
        raw = cam_utils.class_activation_map(features[0], self.head_weight, int(order[0]))
        scan_u8 = prep.scan_mask.astype(np.uint8) * 255
        mask_display = _square_crop(scan_u8, prep.crop_box, DISPLAY_SIZE) > 0
        cam_display, soft = cam_utils.display_map(raw, DISPLAY_SIZE, mask_display)
        heat = cam_utils.heatmap_rgba(cam_display, soft)  # coloured only inside the scan area
        side = prep.image.shape[0]
        mask_224 = _square_crop(scan_u8, prep.crop_box, side) > 0
        cam224 = cam_utils.scale_cam(raw, (side, side))
        inside = cam_utils.energy_inside(cam224, mask_224)
        t["explain"] = time.perf_counter() - s

        referral = decide(
            scores[0].folder, scores[0].probability, self.threshold, self.meta["normal_class"]
        )
        return Analysis(
            True,
            None,
            p_brain,
            scores,
            referral,
            image_png=_png(display),
            heatmap_png=_png(heat),
            overlay_png=_png(cam_utils.overlay(display, cam_display, soft)),
            cam_inside_scan=inside,
            plane_type=plane_type,
            stages=stages,
            stage_stats=stage_stats,
            timings_ms=_ms(t),
            sha256=sha,
            file_format=decoded.fmt,
        )

    @staticmethod
    def _display_image(prep: pp.Preprocessed) -> np.ndarray:
        return _square_crop(prep.work_image, prep.crop_box, DISPLAY_SIZE)


def _fit(img: np.ndarray, size: int) -> np.ndarray:
    """Resize so that the longer side is ``size`` pixels."""
    import cv2

    h, w = img.shape[:2]
    scale = size / max(h, w)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(
        img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interp
    )


def _dashed_rect(img: np.ndarray, box: tuple[int, int, int, int], colour, dash=12, gap=8) -> None:
    import cv2

    x0, y0, x1, y1 = box
    for xa, ya, xb, yb in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        length = max(abs(xb - xa), abs(yb - ya), 1)
        for start in range(0, length, dash + gap):
            a, b = start / length, min(start + dash, length) / length
            p = (round(xa + (xb - xa) * a), round(ya + (yb - ya) * a))
            q = (round(xa + (xb - xa) * b), round(ya + (yb - ya) * b))
            cv2.line(img, p, q, colour, 2, cv2.LINE_AA)


def stage_images(
    decoded: pp.DecodedImage, prep: pp.Preprocessed
) -> tuple[dict[str, bytes], dict[str, float]]:
    """Pictures of the preprocessing steps, for display only (they never reach the model).

    - original: the upload as the app reads it, in greyscale;
    - found: outside the scan area dimmed, its outline in blue, the crop in a dashed box, the text
      strokes that were blanked in cyan and the coloured marks that were filled in amber (both
      thickened slightly so they show at this size);
    - model_input: the 224 x 224 picture the networks see, enlarged without smoothing.
    """
    import cv2

    work = pp._resize_longer_side(decoded.gray, pp.WORK_SIZE)  # the same working image
    mask = prep.scan_mask
    grey3 = np.repeat(work[..., None], 3, axis=2)
    found = (grey3 * 0.3).astype(np.uint8)
    found[mask] = grey3[mask]
    thick = np.ones((3, 3), np.uint8)
    found[cv2.dilate(prep.text_mask.astype(np.uint8), thick) > 0] = (56, 225, 255)
    found[cv2.dilate(prep.inpaint_mask.astype(np.uint8), thick) > 0] = (255, 176, 32)
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(found, contours, -1, (74, 163, 255), 2, cv2.LINE_AA)
    x0, y0, x1, y1 = prep.crop_box
    _dashed_rect(found, (x0, y0, x1 - 1, y1 - 1), (255, 255, 255))
    side = prep.image.shape[0]
    model_input = cv2.resize(prep.image, (side * 2, side * 2), interpolation=cv2.INTER_NEAREST)
    scan_px = int(mask.sum())
    stats = {
        "original_width": int(decoded.gray.shape[1]),
        "original_height": int(decoded.gray.shape[0]),
        "scan_area_share": float(mask.mean()),
        "text_share_of_scan": float(prep.text_mask.sum() / scan_px) if scan_px else 0.0,
        "colour_share_of_scan": float(prep.inpaint_mask.sum() / scan_px) if scan_px else 0.0,
        "model_input_size": side,
    }
    images = {
        "original": _jpeg(_fit(work, STAGE_SIZE)),
        "found": _jpeg(_fit(found, STAGE_SIZE), quality=90),
        "model_input": _jpeg(model_input, quality=92),
    }
    return images, stats


def _square_crop(img: np.ndarray, box: tuple[int, int, int, int], size: int) -> np.ndarray:
    """The same crop and padding as the model input, at another size."""
    import cv2

    x0, y0, x1, y1 = box
    square = pp.pad_to_square(img[y0:y1, x0:x1])
    interp = cv2.INTER_AREA if square.shape[0] > size else cv2.INTER_LINEAR
    return cv2.resize(square, (size, size), interpolation=interp)


def _ms(t: dict[str, float]) -> dict[str, float]:
    return {k: round(v * 1000, 1) for k, v in t.items()}
