"""Tests for fetalscan.preprocess on synthetic images."""

from __future__ import annotations

import io
import subprocess
import sys

import cv2
import numpy as np
import pytest
from PIL import Image

from fetalscan import preprocess as pp
from tests.conftest import dicom_bytes, make_scan, png_bytes


def _work(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return cv2.resize(mask.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST) > 0


def test_scan_area_covers_the_fan_and_drops_screen_marks(scan):
    img, fan = scan
    out = pp.preprocess_bytes(png_bytes(img))
    fan_w = _work(fan, out.scan_mask.shape)
    iou = (fan_w & out.scan_mask).sum() / (fan_w | out.scan_mask).sum()
    assert iou > 0.93
    h, w = out.work_image.shape
    assert out.work_image[: h // 8, int(w * 0.8) :].max() == 0  # text panel
    assert out.work_image[:, : int(w * 0.03)].max() == 0  # grey-scale bar
    assert out.image.shape == (pp.OUTPUT_SIZE, pp.OUTPUT_SIZE)
    assert out.image.dtype == np.uint8


def test_flat_grey_fill_becomes_black():
    rng = np.random.default_rng(1)
    img = np.full((600, 600), 110, np.uint8)
    content = np.clip(rng.rayleigh(30, (300, 380)) + 20, 0, 255).astype(np.uint8)
    rot = cv2.getRotationMatrix2D((300, 300), 25, 1.0)
    canvas = np.zeros_like(img)
    canvas[150:450, 110:490] = content
    inside = np.zeros_like(img)
    inside[150:450, 110:490] = 1
    canvas = cv2.warpAffine(canvas, rot, (600, 600), flags=cv2.INTER_NEAREST)
    inside = cv2.warpAffine(inside, rot, (600, 600), flags=cv2.INTER_NEAREST) > 0
    img[inside] = canvas[inside]
    out = pp.preprocess_bytes(png_bytes(img))
    corners = np.concatenate([out.work_image[:15, :15].ravel(), out.work_image[-15:, -15:].ravel()])
    assert corners.max() == 0
    assert (out.work_image[out.scan_mask] > 0).mean() > 0.9


def test_coloured_calipers_are_inpainted(scan):
    img, _ = scan
    rgb = np.repeat(img[..., None], 3, axis=2)
    cx, cy = img.shape[1] // 2, img.shape[0] // 2
    cross = np.zeros(img.shape, bool)
    cross[cy - 12 : cy + 13, cx - 1 : cx + 2] = True
    cross[cy - 1 : cy + 2, cx - 12 : cx + 13] = True
    rgb[cross] = (255, 230, 0)  # yellow caliper
    out = pp.preprocess_bytes(png_bytes(rgb))
    cross_w = _work(cross, out.scan_mask.shape)
    assert out.inpaint_mask[cross_w].mean() > 0.9
    assert out.inpaint_mask.sum() < 0.02 * out.inpaint_mask.size


def test_aspect_ratio_is_kept_by_padding():
    rng = np.random.default_rng(2)
    img = np.zeros((400, 900), np.uint8)
    img[100:300, 50:850] = np.clip(rng.rayleigh(30, (200, 800)) + 20, 0, 255).astype(np.uint8)
    out = pp.preprocess_bytes(png_bytes(img))
    x0, y0, x1, y1 = out.crop_box
    assert 3.5 < (x1 - x0) / (y1 - y0) < 4.5
    assert out.image[:70].max() == 0 and out.image[-70:].max() == 0  # black bands top and bottom
    assert out.image[112, 5] > 0 and out.image[112, -5] > 0  # content reaches the sides


def test_file_and_bytes_paths_are_identical(tmp_path, scan):
    path = tmp_path / "scan.png"
    path.write_bytes(png_bytes(scan[0]))
    a, b = pp.preprocess_file(path), pp.preprocess_bytes(path.read_bytes())
    assert np.array_equal(a.image, b.image)
    assert np.array_equal(pp.preprocess_file(path).image, a.image)  # deterministic


def test_jpeg_png_and_dicom_decode_to_the_same_grey(scan):
    img = scan[0]
    png = pp.decode_image(png_bytes(img))
    assert png.fmt == "png" and np.array_equal(png.gray, img)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=95)
    jpg = pp.decode_image(buf.getvalue())
    assert jpg.fmt == "jpeg" and np.abs(jpg.gray.astype(int) - img).mean() < 3
    dcm = pp.decode_image(dicom_bytes(img))
    assert dcm.fmt == "dicom" and np.array_equal(dcm.gray, img)


def test_dicom_variants():
    img, _ = make_scan(width=320, height=240, text=False)
    inverted = pp.decode_image(dicom_bytes(255 - img, photometric="MONOCHROME1"))
    assert np.array_equal(inverted.gray, img)
    frames = np.stack([img, 255 - img, img // 2])
    first = pp.decode_image(dicom_bytes(frames))
    assert np.array_equal(first.gray, img)
    rgb = np.repeat(img[..., None], 3, axis=2)
    assert np.array_equal(pp.decode_image(dicom_bytes(rgb, photometric="RGB")).gray, img)
    wide = (img.astype(np.uint16) * 16 + 100).astype(np.uint16)
    lo, hi = float(wide.min()), float(wide.max())
    deep = pp.decode_image(dicom_bytes(wide, window=((lo + hi) / 2, hi - lo + 1)))
    assert deep.gray.dtype == np.uint8 and np.corrcoef(deep.gray.ravel(), img.ravel())[0, 1] > 0.99


@pytest.mark.parametrize("data", [b"", b"not an image at all", b"\x89PNG\r\n\x1a\nbroken"])
def test_unreadable_inputs_raise_a_clear_error(data):
    with pytest.raises(pp.UnsupportedImageError):
        pp.preprocess_bytes(data)


def test_tiny_images_are_rejected():
    with pytest.raises(pp.UnsupportedImageError):
        pp.preprocess_bytes(png_bytes(np.zeros((20, 20), np.uint8)))


def test_to_model_input():
    img = np.full((224, 224), 255, np.uint8)
    x = pp.to_model_input(img)
    assert x.shape == (3, 224, 224) and x.dtype == np.float32
    assert np.allclose(x[:, 0, 0], (1 - pp.IMAGENET_MEAN) / pp.IMAGENET_STD)
    batch = pp.to_model_input(np.stack([img, img]))
    assert batch.shape == (2, 3, 224, 224)


def test_runtime_preprocessing_does_not_import_torch():
    code = "import sys, fetalscan.preprocess; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
