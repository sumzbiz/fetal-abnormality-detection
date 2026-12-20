"""The shipped ONNX pipeline end to end, with tiny models and synthetic images."""

import io

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("onnx")

from fetalscan import preprocess as pp
from fetalscan.inference import DISPLAY_SIZE, Pipeline
from tests.conftest import make_scan, png_bytes
from tests.tiny_models import (
    CLASSES,
    PLANE_TYPE_LOGITS,
    PLANE_TYPE_TEMPERATURE,
    write_tiny_models,
)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    return Pipeline(write_tiny_models(tmp_path_factory.mktemp("models")), threads=1)


def _png_size(data: bytes) -> tuple[int, int]:
    return Image.open(io.BytesIO(data)).size


def test_accepted_scan(pipeline):
    img, _ = make_scan(seed=4)
    data = png_bytes(img)
    a = pipeline.analyse(data)
    assert a.accepted and a.rejection_reason is None
    assert a.plane_brain_probability > 0.99
    assert len(a.scores) == len(CLASSES)
    assert sum(s.probability for s in a.scores) == pytest.approx(1.0, abs=1e-5)
    assert a.scores == sorted(a.scores, key=lambda s: -s.probability)
    assert a.referral is not None
    assert 0.0 <= a.cam_inside_scan <= 1.0
    for png in (a.image_png, a.heatmap_png, a.overlay_png):
        assert _png_size(png) == (DISPLAY_SIZE, DISPLAY_SIZE)
    assert set(a.timings_ms) == {"decode", "preprocess", "plane_check", "classify", "explain"}
    assert a.file_format == "png"
    assert len(a.sha256) == 64


def test_probabilities_follow_the_head(pipeline):
    """The pipeline's probabilities equal softmax(W . GAP(features)) for the tiny model."""
    img, _ = make_scan(seed=5)
    a = pipeline.analyse(png_bytes(img))
    x = pp.to_model_input(pp.preprocess_bytes(png_bytes(img)).image)[None]
    logits, _ = pipeline.classify(x)
    p = np.exp(logits[0] - logits[0].max())
    p /= p.sum()
    by_folder = {s.folder: s.probability for s in a.scores}
    for i, c in enumerate(CLASSES):
        assert by_folder[c["folder"]] == pytest.approx(float(p[i]), abs=1e-5)


def test_plane_check_rejects(tmp_path):
    pipe = Pipeline(write_tiny_models(tmp_path, plane_says_brain=False), threads=1)
    img, _ = make_scan(seed=6)
    a = pipe.analyse(png_bytes(img))
    assert not a.accepted
    assert "brain plane" in a.rejection_reason
    assert a.scores == [] and a.referral is None
    assert "classify" not in a.timings_ms


def test_colour_photo_is_rejected(pipeline):
    rng = np.random.default_rng(0)
    photo = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    photo[..., 0] = 230  # strongly red
    a = pipeline.analyse(png_bytes(photo))
    assert not a.accepted
    assert "colour photo" in a.rejection_reason


def test_unreadable_bytes_raise(pipeline):
    with pytest.raises(pp.UnsupportedImageError):
        pipeline.analyse(b"definitely not an image")


def test_plane_type_is_optional_and_uses_its_temperature(tmp_path):
    data = png_bytes(make_scan(seed=3)[0])
    without = Pipeline(write_tiny_models(tmp_path / "a"), threads=1).analyse(data)
    assert without.accepted and without.plane_type == []
    assert "plane_type" not in without.timings_ms

    a = Pipeline(write_tiny_models(tmp_path / "b", plane_type=True), threads=1).analyse(data)
    assert a.accepted
    names = [p.display_name for p in a.plane_type]
    assert names == ["Trans-ventricular", "Trans-cerebellar", "Trans-thalamic"]  # highest first
    expected = np.exp(np.array(PLANE_TYPE_LOGITS) / PLANE_TYPE_TEMPERATURE)
    expected /= expected.sum()
    assert a.plane_type[0].probability == pytest.approx(expected.max(), abs=1e-5)
    assert sum(p.probability for p in a.plane_type) == pytest.approx(1.0, abs=1e-5)
    assert "plane_type" in a.timings_ms


def test_plane_type_is_not_run_on_rejected_images(tmp_path):
    pipe = Pipeline(write_tiny_models(tmp_path, plane_says_brain=False, plane_type=True), threads=1)
    a = pipe.analyse(png_bytes(make_scan(seed=3)[0]))
    assert not a.accepted and a.plane_type == []


def test_step_pictures_and_their_numbers(pipeline):
    img, fan = make_scan(seed=5)
    a = pipeline.analyse(png_bytes(img))
    assert set(a.stages) == {"original", "found", "model_input"}
    for jpeg in a.stages.values():
        assert jpeg[:2] == b"\xff\xd8"  # JPEG
    s = a.stage_stats
    assert (s["original_width"], s["original_height"]) == (800, 560)
    assert s["model_input_size"] == 224
    assert s["scan_area_share"] == pytest.approx(fan.mean(), abs=0.1)
    assert 0 <= s["text_share_of_scan"] < 0.2 and 0 <= s["colour_share_of_scan"] < 0.2


def test_rejected_images_still_get_step_pictures(tmp_path):
    pipe = Pipeline(write_tiny_models(tmp_path, plane_says_brain=False), threads=1)
    a = pipe.analyse(png_bytes(make_scan(seed=6)[0]))
    assert not a.accepted
    assert set(a.stages) == {"original", "found", "model_input"}
