"""Temperature scaling on the validation split, with the exported ONNX classifier.

Fits one temperature T by minimising the picture-weighted negative log-likelihood of the
validation files (each file weighted 1 / copies of its picture), and reports the top-label
expected calibration error (ECE, 15 equal-width bins) before and after.

Writes T into models/release/classifier.json, the validation logits to
models/release/val_logits.npz (for scripts/choose_threshold.py), reports/calibration.json and
reports/figures/reliability_val.png. Validation data only.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from fetalscan import plots
from fetalscan.datasets_cache import open_cache
from fetalscan.io_utils import read_json, write_json
from fetalscan.metrics import expected_calibration_error, softmax
from fetalscan.onnx_eval import run_batches, session
from fetalscan.paths import FIGURES_DIR, MODELS_DIR, REPORTS_DIR

RELEASE_DIR = MODELS_DIR / "release"


def weighted_nll(logits: np.ndarray, y: np.ndarray, w: np.ndarray, t: float) -> float:
    p = softmax(logits, t)[np.arange(len(y)), y]
    return float((w * -np.log(np.clip(p, 1e-12, 1))).sum() / w.sum())


def main() -> None:
    images, index = open_cache("roboflow")
    val = index[index["split"] == "val"]
    sess = session(RELEASE_DIR / "classifier.onnx")
    (logits,) = run_batches(sess, images, val.index.to_numpy(), ["logits"])
    y = val["label"].to_numpy()
    w = 1.0 / val["n_copies"].to_numpy(dtype=float)
    np.savez_compressed(
        RELEASE_DIR / "val_logits.npz",
        logits=logits,
        labels=y,
        n_copies=val["n_copies"].to_numpy(),
        groups=val["group"].to_numpy(),
    )

    res = minimize_scalar(
        lambda log_t: weighted_nll(logits, y, w, float(np.exp(log_t))),
        bounds=(np.log(0.05), np.log(20.0)),
        method="bounded",
    )
    t = float(np.exp(res.x))
    ece_before, diag_before = expected_calibration_error(softmax(logits), y, w)
    ece_after, diag_after = expected_calibration_error(softmax(logits, t), y, w)
    nll_before, nll_after = weighted_nll(logits, y, w, 1.0), weighted_nll(logits, y, w, t)

    meta_path = RELEASE_DIR / "classifier.json"
    meta = read_json(meta_path)
    meta.update({"temperature": t, "calibrated": True})
    write_json(meta_path, meta)
    write_json(
        REPORTS_DIR / "calibration.json",
        {
            "produced_by": "scripts/calibrate.py",
            "model_version": meta["model_version"],
            "split": "val",
            "temperature": t,
            "ece_before": ece_before,
            "ece_after": ece_after,
            "nll_before": nll_before,
            "nll_after": nll_after,
            "bins": 15,
            "reliability_before": diag_before,
            "reliability_after": diag_after,
            "note": (
                "Fitted and measured on the same 33 validation pictures, so the 'after' ECE is "
                "optimistic; the test ECE is in reports/test_metrics.json."
            ),
        },
    )
    print(
        f"T = {t:.3f}; ECE {ece_before:.3f} -> {ece_after:.3f}; NLL {nll_before:.3f} -> {nll_after:.3f}"
    )

    plots.setup()
    fig, axes = plots.plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True)
    for ax, diag, title, ece in (
        (axes[0], diag_before, "Before (T = 1)", ece_before),
        (axes[1], diag_after, f"After (T = {t:.2f})", ece_after),
    ):
        centres = [
            (lo + hi) / 2 for lo, hi in zip(diag["bin_lower"], diag["bin_upper"], strict=True)
        ]
        ax.bar(centres, diag["accuracy"], width=1 / 15 - 0.008, color=plots.SERIES_1, zorder=2)
        ax.plot([0, 1], [0, 1], color=plots.INK_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=3)
        ax.annotate("perfect calibration", (0.62, 0.55), rotation=38, color=plots.INK_2, fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"{title}: ECE {ece:.3f}")
        ax.set_xlabel("Confidence of the top class")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Accuracy in the bin")
    fig.suptitle(
        "Reliability on the validation split (picture-weighted)",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="semibold",
        color=plots.INK,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "reliability_val.png")


if __name__ == "__main__":
    main()
