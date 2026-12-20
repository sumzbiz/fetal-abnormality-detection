"""Export the selected classifier and the plane check to ONNX, with their metadata.

Writes, under models/release/ (git-ignored; published as a GitHub Release asset):
- classifier.onnx (inputs ``input`` (N, 3, 224, 224); outputs ``logits`` and ``features``) and
  classifier.json (classes, head weights for the CAM, version, SHA-256, ...);
- plane_check.onnx (output ``logits``: other, brain) and plane_check.json (acceptance threshold).

classifier.json starts with temperature 1 and a placeholder referral threshold;
scripts/calibrate.py and then scripts/choose_threshold.py fill them in. Each export is checked
against PyTorch on random input.
"""

from __future__ import annotations

from datetime import date

from fetalscan.datasets_cache import cache_fingerprint
from fetalscan.export import (
    check_onnx_matches,
    classifier_metadata,
    export_onnx,
    load_checkpoint,
    sha256,
    write_metadata,
)
from fetalscan.io_utils import read_json
from fetalscan.models import DISPLAY_NAMES
from fetalscan.paths import MODELS_DIR, REPO_ROOT, REPORTS_DIR
from fetalscan.train import class_names

RELEASE_DIR = MODELS_DIR / "release"


def main() -> None:
    selection = read_json(REPORTS_DIR / "selection.json")
    model, ckpt = load_checkpoint(REPO_ROOT / selection["checkpoint"])
    path = RELEASE_DIR / "classifier.onnx"
    export_onnx(model, path)
    diff = check_onnx_matches(model, path)
    folders, names = class_names()
    meta = classifier_metadata(
        model,
        ckpt,
        path,
        folders,
        names,
        extra={
            "val_macro_f1_mean_over_seeds": selection["chosen_val_macro_f1_mean"],
            "calibrated": False,
            "threshold_chosen": False,
            "onnx_check_max_abs_logit_diff": diff,
        },
    )
    write_metadata(RELEASE_DIR / "classifier.json", meta)
    print(f"classifier: {meta['model_version']} (max |ONNX - PyTorch| logit diff {diff:.2e})")

    plane, pck = load_checkpoint(MODELS_DIR / "plane_check" / "plane_check.pt")
    ppath = RELEASE_DIR / "plane_check.onnx"
    export_onnx(plane, ppath, with_features=False)
    pdiff = check_onnx_matches(plane, ppath)
    digest = sha256(ppath)
    write_metadata(
        RELEASE_DIR / "plane_check.json",
        {
            "model_version": f"plane-{pck['arch']}-{date.today():%Y%m%d}-{digest[:8]}",
            "arch": pck["arch"],
            "arch_display_name": DISPLAY_NAMES[pck["arch"]],
            "classes": pck["class_folders"],
            "threshold": float(pck["threshold"]),
            "best_epoch": pck["epoch"],
            "preprocess_fingerprint": cache_fingerprint(),
            "onnx_file": ppath.name,
            "onnx_sha256": digest,
            "onnx_check_max_abs_logit_diff": pdiff,
        },
    )
    print(f"plane check exported (diff {pdiff:.2e}, threshold {pck['threshold']:.3f})")


if __name__ == "__main__":
    main()
