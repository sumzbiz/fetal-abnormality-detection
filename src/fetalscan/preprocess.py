"""Image preprocessing, shared by training and the app (numpy, OpenCV, Pillow, pydicom; no torch).

The same function prepares training images and uploaded scans:

1. Decode JPEG, PNG (and other Pillow formats) or DICOM (first frame of a multi-frame file) to a
   grey image, and note strongly coloured pixels (coloured calipers or text).
2. Scale so the longer side is ``WORK_SIZE`` pixels.
3. Find the scan area: the convex hull of the large textured regions that are at least
   ``THICK_KERNEL`` pixels across, so thin structures (text, grey-scale bars, depth ticks) do not
   stretch it. Everything outside the area (black margins, grey fill, text panels, bars) is set to
   black, and so are thin bright strokes on a flat background (text) inside it.
4. Inpaint coloured marks inside the scan area.
5. Crop to the scan area, pad to a square with black, and resize to ``OUTPUT_SIZE``.

``to_model_input`` turns the result into the normalised 3-channel float array the network takes.
White marks inside the scan area are not removed: in this dataset the small bright spots inside
the scan are tissue echoes, and removing them would damage the anatomy.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

PREPROCESS_VERSION = "1"
WORK_SIZE = 640
OUTPUT_SIZE = 224
MIN_SIDE = 32
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Scan-area detection, in working-size pixels.
TEXTURE_WINDOW = 5  # local standard deviation window
TEXTURE_STD = 1.5  # below this a pixel counts as flat (black margin, grey fill, smooth bar)
THICK_KERNEL = 21  # textured structures thinner than this (text, bars, ticks) are ignored
MIN_REGION_FRACTION = 0.005  # thick regions smaller than this share of the frame are ignored
DARK_TARGET = 160.0  # very dark frames are brightened to this (for finding the area only) ...
DARK_MAX_GAIN = 8.0  # ... by at most this factor
STROKE_LEVEL = 120  # thin bright strokes (text) are at least this bright ...
STROKE_TOPHAT = 60  # ... and this much brighter than their surroundings
COLOUR_CHROMA = 40  # max(R, G, B) - min(R, G, B) above this counts as coloured


class UnsupportedImageError(ValueError):
    """The input is not an image that can be read, or it is too small."""


@dataclass
class DecodedImage:
    gray: np.ndarray  # uint8 (H, W)
    colour_mask: np.ndarray | None  # bool (H, W), strongly coloured pixels; None if there are none
    fmt: str  # "jpeg", "png", "dicom", ...


@dataclass
class Preprocessed:
    image: np.ndarray  # uint8 (OUTPUT_SIZE, OUTPUT_SIZE): the network's view of the scan
    work_image: np.ndarray  # uint8, working size, after blanking and inpainting
    scan_mask: np.ndarray  # bool, working size
    inpaint_mask: np.ndarray  # bool, working size: pixels that were inpainted
    text_mask: np.ndarray  # bool, working size: thin text strokes set to black inside the area
    crop_box: tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive) in the working image


def sniff_format(data: bytes) -> str:
    """Name the file format from its first bytes (the file name is not trusted)."""
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if len(data) > 132 and data[128:132] == b"DICM":
        return "dicom"
    if data[:2] == b"BM":
        return "bmp"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return "unknown"


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    """Scale any numeric array to 0-255 (min-max); 8-bit input is returned unchanged."""
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float64)
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    if hi <= lo:
        return np.zeros(arr.shape, np.uint8)
    return np.round((arr - lo) * (255.0 / (hi - lo))).astype(np.uint8)


def _from_rgb(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    rgb = _to_uint8(rgb[..., :3])
    gray = np.asarray(Image.fromarray(rgb, "RGB").convert("L"))
    chroma = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
    colour = chroma > COLOUR_CHROMA
    return gray, (colour if colour.any() else None)


def _decode_pillow(data: bytes, fmt: str) -> DecodedImage:
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
                return DecodedImage(_to_uint8(np.asarray(im)), None, fmt)
            if im.mode in ("L", "1"):
                return DecodedImage(np.asarray(im.convert("L")), None, fmt)
            gray, colour = _from_rgb(np.asarray(im.convert("RGB")))
            return DecodedImage(gray, colour, fmt)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise UnsupportedImageError(f"Could not read this {fmt.upper()} image ({exc}).") from exc


def _decode_dicom(data: bytes) -> DecodedImage:
    import pydicom
    from pydicom.pixels import apply_voi_lut, pixel_array

    try:
        ds = pydicom.dcmread(io.BytesIO(data))
    except Exception as exc:  # pydicom raises several types for damaged files
        raise UnsupportedImageError("Could not read this DICOM file.") from exc
    try:
        frames = int(ds.get("NumberOfFrames", 1) or 1)
        arr = pixel_array(ds, index=0) if frames > 1 else ds.pixel_array
    except Exception as exc:  # and many types for missing or failing pixel decoders
        syntax = ds.file_meta.get("TransferSyntaxUID") if hasattr(ds, "file_meta") else None
        name = getattr(syntax, "name", "unknown encoding")
        raise UnsupportedImageError(
            f"Could not decode the DICOM image ({name}). Export it as PNG or JPEG, or as "
            "uncompressed DICOM."
        ) from exc
    photometric = str(ds.get("PhotometricInterpretation", "MONOCHROME2")).upper()
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        gray, colour = _from_rgb(arr)
        return DecodedImage(gray, colour, "dicom")
    if arr.ndim != 2:
        raise UnsupportedImageError(f"Unexpected DICOM pixel layout {arr.shape}.")
    if "WindowCenter" in ds or "VOILUTSequence" in ds:
        arr = apply_voi_lut(arr, ds, index=0)
    gray = _to_uint8(arr)
    if photometric == "MONOCHROME1":
        gray = 255 - gray
    return DecodedImage(gray, None, "dicom")


def decode_image(data: bytes) -> DecodedImage:
    """Decode an uploaded or stored image file to grey (see the module docstring)."""
    if not data:
        raise UnsupportedImageError("The file is empty.")
    fmt = sniff_format(data)
    if fmt == "unknown":
        raise UnsupportedImageError("This is not a JPEG, PNG or DICOM image.")
    decoded = _decode_dicom(data) if fmt == "dicom" else _decode_pillow(data, fmt)
    if min(decoded.gray.shape[:2]) < MIN_SIDE:
        raise UnsupportedImageError(f"The image is too small (under {MIN_SIDE} pixels on a side).")
    return decoded


def _disc(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _resize_longer_side(img: np.ndarray, size: int, interpolation: int | None = None) -> np.ndarray:
    h, w = img.shape[:2]
    scale = size / max(h, w)
    if interpolation is None:
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    new = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(img, new, interpolation=interpolation)


def _bright_strokes(gray: np.ndarray) -> np.ndarray:
    """Thin bright strokes (screen text glyphs, ticks, thin lines) as a bool mask."""
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, _disc(3))
    return (gray >= STROKE_LEVEL) & (tophat >= STROKE_TOPHAT)


def _stretch_dark(gray: np.ndarray) -> np.ndarray:
    """Float copy with dark frames brightened (99th percentile to ``DARK_TARGET``), for masks."""
    g = gray.astype(np.float32)
    p99 = float(np.percentile(gray, 99))
    if 0 < p99 < DARK_TARGET:
        g *= min(DARK_TARGET / p99, DARK_MAX_GAIN)
    return g


def _textured(gray: np.ndarray) -> np.ndarray:
    """uint8 mask of textured pixels, ignoring thin bright strokes such as text."""
    strokes = cv2.dilate(_bright_strokes(gray).astype(np.uint8), _disc(5)) > 0
    g = _stretch_dark(gray)
    g[strokes] = 0
    window = (TEXTURE_WINDOW, TEXTURE_WINDOW)
    mean = cv2.blur(g, window)
    var = cv2.blur(g * g, window) - mean * mean
    textured = (np.sqrt(np.maximum(var, 0)) >= TEXTURE_STD).astype(np.uint8)
    return cv2.morphologyEx(textured, cv2.MORPH_CLOSE, _disc(5))


def _thick_regions(gray: np.ndarray, textured: np.ndarray | None = None) -> np.ndarray:
    """uint8 mask of textured regions at least ``THICK_KERNEL`` pixels across."""
    if textured is None:
        textured = _textured(gray)
    # A zero border, so thin strips along the image edge (grey-scale bars) are removed too.
    thick = cv2.morphologyEx(
        textured, cv2.MORPH_OPEN, _disc(THICK_KERNEL), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    return thick if thick.any() else textured


def scan_area_mask(gray: np.ndarray, thick: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask of the scan area: convex hull of the large, thick textured regions."""
    if thick is None:
        thick = _thick_regions(gray)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(thick, connectivity=8)
    if n <= 1:
        return np.ones(gray.shape, dtype=bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.flatnonzero(areas >= MIN_REGION_FRACTION * gray.size)
    if keep.size == 0:
        keep = np.array([1 + int(areas.argmax())])
    points = cv2.findNonZero(np.isin(labels, keep).astype(np.uint8))
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(points), 1)
    return mask.astype(bool)


def text_stroke_mask(
    gray: np.ndarray, scan_mask: np.ndarray, textured: np.ndarray | None = None
) -> np.ndarray:
    """Thin bright strokes on a flat background (screen text) inside the scan area.

    A stroke counts as text only where its surroundings are flat once the strokes themselves are
    ignored (``textured`` is 0): a glyph on a black or plain panel. Thin echoes inside tissue sit on
    speckle, so they are kept.
    """
    if textured is None:
        textured = _textured(gray)
    strokes = _bright_strokes(gray) & scan_mask & (textured == 0)
    return cv2.dilate(strokes.astype(np.uint8), _disc(3)) > 0


def pad_to_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    side = max(h, w)
    out = np.zeros((side, side), dtype=img.dtype)
    top, left = (side - h) // 2, (side - w) // 2
    out[top : top + h, left : left + w] = img
    return out


def preprocess_decoded(decoded: DecodedImage, output_size: int = OUTPUT_SIZE) -> Preprocessed:
    work = _resize_longer_side(decoded.gray, WORK_SIZE)
    textured = _textured(work)
    mask = scan_area_mask(work, _thick_regions(work, textured))
    text = text_stroke_mask(work, mask, textured)
    out = np.where(mask & ~text, work, 0).astype(np.uint8)
    inpaint = np.zeros(work.shape, dtype=bool)
    if decoded.colour_mask is not None:
        colour = cv2.resize(
            decoded.colour_mask.astype(np.uint8), work.shape[::-1], interpolation=cv2.INTER_NEAREST
        )
        inpaint = (cv2.dilate(colour, _disc(3)) > 0) & mask
        if inpaint.any():
            out = cv2.inpaint(out, inpaint.astype(np.uint8), 3, cv2.INPAINT_TELEA)
            out[~mask] = 0
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    square = pad_to_square(out[y0:y1, x0:x1])
    interpolation = cv2.INTER_AREA if square.shape[0] > output_size else cv2.INTER_LINEAR
    image = cv2.resize(square, (output_size, output_size), interpolation=interpolation)
    return Preprocessed(image, out, mask, inpaint, text, (x0, y0, x1, y1))


def preprocess_bytes(data: bytes, output_size: int = OUTPUT_SIZE) -> Preprocessed:
    """Preprocess an image file's bytes (the app's path)."""
    return preprocess_decoded(decode_image(data), output_size)


def preprocess_file(path: str | Path, output_size: int = OUTPUT_SIZE) -> Preprocessed:
    """Preprocess an image file on disk (the training path; same code as ``preprocess_bytes``)."""
    return preprocess_bytes(Path(path).read_bytes(), output_size)


def to_model_input(image: np.ndarray) -> np.ndarray:
    """uint8 grey image(s) (..., H, W) -> float32 (..., 3, H, W), ImageNet-normalised."""
    x = image.astype(np.float32) / 255.0
    x = (x[..., None] - IMAGENET_MEAN) / IMAGENET_STD
    return np.moveaxis(x, -1, -3).astype(np.float32, copy=False)
