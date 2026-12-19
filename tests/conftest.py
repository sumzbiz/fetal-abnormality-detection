"""Synthetic test images (no dataset images are used in tests)."""

from __future__ import annotations

import io

import cv2
import numpy as np
import pytest
from PIL import Image


def make_scan(
    width: int = 800,
    height: int = 560,
    seed: int = 0,
    text: bool = True,
    background: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """A fake ultrasound screen: a speckled fan with a skull ellipse, plus screen marks outside it.

    Returns the grey image and the boolean fan mask.
    """
    rng = np.random.default_rng(seed)
    img = np.full((height, width), background, np.uint8)
    fan = np.zeros((height, width), np.uint8)
    radius = int(height * 1.05)
    cv2.ellipse(fan, (width // 2, -int(height * 0.08)), (radius, radius), 90, -34, 34, 255, -1)
    speckle = np.clip(rng.rayleigh(28, (height, width)) + 15, 0, 255).astype(np.uint8)
    img[fan > 0] = speckle[fan > 0]
    skull = np.zeros_like(img)
    cv2.ellipse(skull, (width // 2, height // 2), (width // 6, height // 5), 0, 0, 360, 230, 7)
    img[(skull > 0) & (fan > 0)] = 230
    if text:
        for i, line in enumerate(["60 / 23Hz", "Gn -5", "C5 / M7"]):
            cv2.putText(
                img, line, (width - 150, 30 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 1
            )
        img[40:200, 4:14] = np.linspace(250, 10, 160).astype(np.uint8)[:, None]  # grey-scale bar
        for y in range(80, 480, 40):  # depth ticks
            img[y : y + 2, 30:38] = 255
    return img, fan > 0


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def dicom_bytes(
    pixels: np.ndarray,
    photometric: str = "MONOCHROME2",
    window: tuple[float, float] | None = None,
) -> bytes:
    """Uncompressed DICOM (with the file preamble). ``pixels``: (H, W), (F, H, W) or (H, W, 3)."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.6.1"  # ultrasound image
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "US"
    rgb = photometric == "RGB"
    if pixels.ndim == 3 and not rgb:
        ds.NumberOfFrames = pixels.shape[0]
        h, w = pixels.shape[1:]
    else:
        h, w = pixels.shape[:2]
    ds.Rows, ds.Columns = h, w
    ds.SamplesPerPixel = 3 if rgb else 1
    if rgb:
        ds.PlanarConfiguration = 0
    ds.PhotometricInterpretation = photometric
    bits = 16 if pixels.dtype == np.uint16 else 8
    ds.BitsAllocated = ds.BitsStored = bits
    ds.HighBit = bits - 1
    ds.PixelRepresentation = 0
    if window:
        ds.WindowCenter, ds.WindowWidth = window
    ds.PixelData = np.ascontiguousarray(pixels).tobytes()
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


@pytest.fixture
def scan() -> tuple[np.ndarray, np.ndarray]:
    return make_scan()
