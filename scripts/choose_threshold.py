"""Choose the referral threshold on the validation split, favouring sensitivity.

Referral rule (fetalscan.referral): refer when the top class is not normal, or when it is normal
with calibrated confidence below the threshold t. Raising t refers more scans: it can only catch
more abnormal scans, at the cost of referring more normal ones.

Rule fixed in the plan: the smallest t at which at least 97 % of the abnormal validation pictures
are referred (picture-weighted). Writes t into models/release/classifier.json, the trade-off curve
to reports/referral_threshold.json and reports/figures/referral_tradeoff_val.png.
"""

from __future__ import annotations

import argparse

import numpy as np

from fetalscan import plots
from fetalscan.io_utils import read_json, write_json
from fetalscan.metrics import softmax
from fetalscan.paths import FIGURES_DIR, MODELS_DIR, REPORTS_DIR

RELEASE_DIR = MODELS_DIR / "release"


def referral_curve(probs: np.ndarray, y: np.ndarray, w: np.ndarray, normal: int, grid: np.ndarray):
    top = probs.argmax(1)
    conf = probs.max(1)
    abnormal = y != normal
    rows = []
    for t in grid:
        referred = (top != normal) | (conf < t)
        rows.append(
            {
                "threshold": float(t),
                "sensitivity": float(w[abnormal & referred].sum() / w[abnormal].sum()),
                "normal_referred": float(w[~abnormal & referred].sum() / w[~abnormal].sum()),
                "referral_rate": float(w[referred].sum() / w.sum()),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-sensitivity", type=float, default=0.97)
    args = parser.parse_args()
    meta_path = RELEASE_DIR / "classifier.json"
    meta = read_json(meta_path)
    if not meta.get("calibrated"):
        raise SystemExit("Run scripts/calibrate.py first.")
    data = np.load(RELEASE_DIR / "val_logits.npz")
    probs = softmax(data["logits"], meta["temperature"])
    y = data["labels"]
    w = 1.0 / data["n_copies"].astype(float)
    normal = [c["folder"] for c in meta["classes"]].index(meta["normal_class"])
    grid = np.round(np.linspace(0, 1, 201), 3)
    curve = referral_curve(probs, y, w, normal, grid)
    reaching = [r for r in curve if r["sensitivity"] >= args.target_sensitivity - 1e-12]
    chosen = reaching[0] if reaching else curve[-1]
    meta.update({"referral_threshold": chosen["threshold"], "threshold_chosen": True})
    write_json(meta_path, meta)
    write_json(
        REPORTS_DIR / "referral_threshold.json",
        {
            "produced_by": "scripts/choose_threshold.py",
            "model_version": meta["model_version"],
            "split": "val",
            "target_sensitivity": args.target_sensitivity,
            "reached": bool(reaching),
            "chosen": chosen,
            "at_zero_threshold": curve[0],
            "curve": curve,
            "abnormal_val_pictures": float(w[y != normal].sum()),
            "normal_val_pictures": float(w[y == normal].sum()),
        },
    )
    print(
        f"threshold {chosen['threshold']:.3f}: val sensitivity {chosen['sensitivity']:.3f}, "
        f"normals referred {chosen['normal_referred']:.3f}, referral rate {chosen['referral_rate']:.3f}"
    )

    plots.setup()
    fig, ax = plots.plt.subplots(figsize=(7.2, 3.8))
    t = [r["threshold"] for r in curve]
    ax.plot(t, [r["sensitivity"] for r in curve], color=plots.SERIES_1, linewidth=2)
    ax.plot(t, [r["normal_referred"] for r in curve], color=plots.SERIES_2, linewidth=2)
    ax.annotate(
        "abnormal pictures referred (sensitivity)",
        (0.02, curve[0]["sensitivity"] + 0.03),
        color=plots.INK,
        fontsize=9,
    )
    mid = curve[len(curve) // 2]
    ax.annotate(
        "normal pictures referred",
        (0.5, mid["normal_referred"] + 0.03),
        color=plots.INK,
        fontsize=9,
    )
    plots.reference_line(
        ax, chosen["threshold"], f"chosen t = {chosen['threshold']:.2f}", horizontal=False
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Referral threshold on the confidence of a 'normal' suggestion")
    ax.set_ylabel("Share of validation pictures")
    ax.set_title("Referral trade-off on the validation split")
    fig.savefig(FIGURES_DIR / "referral_tradeoff_val.png")


if __name__ == "__main__":
    main()
