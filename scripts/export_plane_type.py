"""Export the plane-type model to ONNX with its metadata.

Writes models/release/plane_type.onnx (output ``logits``: trans-thalamic, trans-ventricular,
trans-cerebellar) and models/release/plane_type.json (classes, display names, the temperature
fitted on validation by scripts/train_plane_type.py, version, SHA-256). The export is checked
against PyTorch on random input. The classifier and plane check are not touched.
"""

from __future__ import annotations

from datetime import date

from fetalscan.datasets_cache import cache_fingerprint
from fetalscan.export import (
    check_onnx_matches,
    export_onnx,
    load_checkpoint,
    sha256,
    write_metadata,
)
from fetalscan.io_utils import read_json
from fetalscan.models import DISPLAY_NAMES
from fetalscan.paths import MODELS_DIR, REPORTS_DIR

RELEASE_DIR = MODELS_DIR / "release"


def main() -> None:
    model, ckpt = load_checkpoint(MODELS_DIR / "plane_type" / "plane_type.pt")
    path = RELEASE_DIR / "plane_type.onnx"
    export_onnx(model, path, with_features=False)
    diff = check_onnx_matches(model, path)
    digest = sha256(path)
    val = read_json(REPORTS_DIR / "plane_type_val.json")
    meta = {
        "model_version": f"planetype-{ckpt['arch']}-s{ckpt['seed']}-{date.today():%Y%m%d}-"
        f"{digest[:8]}",
        "arch": ckpt["arch"],
        "arch_display_name": DISPLAY_NAMES[ckpt["arch"]],
        "classes": ckpt["class_folders"],
        "display_names": ckpt["display_names"],
        "temperature": float(ckpt["temperature"]),
        "seed": ckpt["seed"],
        "best_epoch": ckpt["epoch"],
        "val_macro_f1": val["val_after_temperature"]["macro_f1"],
        "preprocess_fingerprint": cache_fingerprint(),
        "onnx_file": path.name,
        "onnx_sha256": digest,
        "onnx_check_max_abs_logit_diff": diff,
    }
    write_metadata(RELEASE_DIR / "plane_type.json", meta)
    print(f"plane type exported: {meta['model_version']} (max logit diff {diff:.2e})")


if __name__ == "__main__":
    main()
