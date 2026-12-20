"""Evaluate the plane-type model once on the held-out FETAL_PLANES_DB test patients.

Runs the exported ONNX model (models/release/plane_type.onnx, with the temperature from
plane_type.json) on the cached, preprocessed test images (the app's preprocessing) and reports
accuracy, macro-F1, per-class precision, recall and F1, the confusion matrix and the calibration
error, with 95 % intervals from resampling whole patients (2000 resamples). It also describes which
plane it names on the Roboflow test pictures; those have no plane labels, so that part is a
description, not an accuracy.

Refuses to run again while reports/plane_type_test_run.json exists. ``--rehearse`` runs the same
code on the validation patients, writes to .cache/rehearsal/ and never reads the test split or
touches the marker.

Writes reports/plane_type_test.json, reports/plane_type_test_run.json and
reports/figures/plane_type_confusion_test.png.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from fetalscan import plots
from fetalscan.datasets_cache import open_cache
from fetalscan.export import sha256
from fetalscan.io_utils import read_json, write_json
from fetalscan.metrics import (
    classification_summary,
    cluster_bootstrap,
    confusion,
    expected_calibration_error,
    softmax,
)
from fetalscan.onnx_eval import run_batches, session
from fetalscan.paths import CACHE_DIR, MODELS_DIR, REPO_ROOT, REPORTS_DIR
from fetalscan.plane_type import PLANES, plane_frame
from fetalscan.train import git_state

RELEASE_DIR = MODELS_DIR / "release"
FIGURES_DIR = REPORTS_DIR / "figures"
N_BOOT = 2000


def figure(cm: np.ndarray, names: list[str], fig_dir: Path, split: str) -> Path:
    plots.setup()
    fig_dir.mkdir(parents=True, exist_ok=True)
    k = len(names)
    support = cm.sum(axis=1)
    share = np.divide(cm, support[:, None], out=np.zeros_like(cm), where=support[:, None] > 0)
    fig, ax = plots.plt.subplots(figsize=(5.6, 4.6))
    ax.imshow(share, cmap=plots.BLUES, vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            ax.text(
                j,
                i,
                f"{share[i, j]:.0%}\n({cm[i, j]:.0f})",
                ha="center",
                va="center",
                fontsize=9,
                color="#ffffff" if share[i, j] > 0.55 else plots.INK,
            )
    ax.set_xticks(range(k), names, rotation=20, ha="right")
    ax.set_yticks(range(k), [f"{n} ({support[i]:.0f})" for i, n in enumerate(names)])
    ax.grid(False)
    ax.set_xlabel("Plane named by the model")
    ax.set_ylabel(f"True plane ({split} images)")
    ax.set_title(f"Plane type ({split}): share of each true plane")
    path = fig_dir / f"plane_type_confusion_{split}.png"
    fig.savefig(path)
    plots.plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rehearse", action="store_true", help="run on validation instead")
    args = parser.parse_args()
    split = "val" if args.rehearse else "test"
    out_dir = CACHE_DIR / "rehearsal" if args.rehearse else REPORTS_DIR
    fig_dir = out_dir / "figures" if args.rehearse else FIGURES_DIR
    marker = REPORTS_DIR / "plane_type_test_run.json"
    if not args.rehearse and marker.exists():
        raise SystemExit(f"The plane-type test was already run ({marker}). It is run once.")

    onnx_path = RELEASE_DIR / "plane_type.onnx"
    meta = read_json(RELEASE_DIR / "plane_type.json")
    started = datetime.now().isoformat(timespec="seconds")
    if not args.rehearse:
        write_json(
            marker,
            {"status": "started", "started": started, "model_version": meta["model_version"]},
        )

    names = [p[1] for p in PLANES]
    if meta["display_names"] != names:
        raise SystemExit("plane_type.json lists the planes in a different order.")
    t = float(meta["temperature"])
    sess = session(onnx_path)
    images, _ = open_cache("plane_check")
    frame = plane_frame()
    rows = frame[frame["split"] == split]
    (logits,) = run_batches(sess, images, rows.index.to_numpy(), ["logits"])
    probs = softmax(logits, t)
    y = rows["plane_label"].to_numpy()
    pred = probs.argmax(1)
    ones = np.ones(len(y))
    summary = classification_summary(y, pred, ones, len(names))
    cm = confusion(y, pred, ones, len(names))
    ece, diagram = expected_calibration_error(probs, y, ones)

    def statistic(idx: np.ndarray) -> dict[str, float]:
        s = classification_summary(y[idx], pred[idx], ones[idx], len(names))
        out = {"accuracy": s["accuracy"], "macro_f1": s["macro_f1"]}
        for c, n in enumerate(names):
            out[f"recall {n}"] = s["per_class"]["recall"][c]
        return out

    ci = cluster_bootstrap(rows["patient"].to_numpy(), statistic, n_resamples=N_BOOT, seed=0)

    # Roboflow test pictures: no plane labels, so only which plane is named (picture-weighted).
    rf_images, rf_index = open_cache("roboflow")
    rf = rf_index[rf_index["split"] == split]
    (rf_logits,) = run_batches(sess, rf_images, rf.index.to_numpy(), ["logits"])
    rf_pred = softmax(rf_logits, t).argmax(1)
    w = 1.0 / rf["n_copies"].to_numpy(dtype=float)
    rf_share = {n: float(w[rf_pred == c].sum() / w.sum()) for c, n in enumerate(names)}

    fig = figure(cm, names, fig_dir, split)
    result = {
        "produced_by": "scripts/evaluate_plane_type.py" + (" --rehearse" if args.rehearse else ""),
        "split": split,
        "evaluated": started,
        "model_version": meta["model_version"],
        "classes": names,
        "temperature": t,
        "images": {n: int((y == c).sum()) for c, n in enumerate(names)},
        "patients": int(rows["patient"].nunique()),
        "accuracy": summary["accuracy"],
        "macro_f1": summary["macro_f1"],
        "per_class": summary["per_class"],
        "confusion": cm.tolist(),
        "ece": ece,
        "reliability": diagram,
        "ci95": ci,
        "bootstrap": {"resamples": N_BOOT, "unit": "patient"},
        "roboflow_named_share": rf_share,
        "roboflow_pictures": int(rf["image_id"].nunique()),
        "figure": fig.relative_to(REPO_ROOT).as_posix(),
    }
    out = out_dir / f"plane_type_{split}.json"
    write_json(out, result)
    if not args.rehearse:
        write_json(
            marker,
            {
                "status": "done",
                "started": started,
                "finished": datetime.now().isoformat(timespec="seconds"),
                "model_version": meta["model_version"],
                "plane_type_onnx_sha256": sha256(onnx_path),
                **git_state(),
                "test_images": len(rows),
            },
        )
    print(
        f"[plane-type {split}] accuracy {summary['accuracy']:.3f} "
        f"(CI {ci['accuracy'][0]:.3f}-{ci['accuracy'][1]:.3f}), macro-F1 {summary['macro_f1']:.3f}, "
        f"recall {[round(r, 3) for r in summary['per_class']['recall']]}, ECE {ece:.3f}"
    )
    print(f"Roboflow {split} pictures named as: {rf_share}")
    print("wrote", out)


if __name__ == "__main__":
    main()
