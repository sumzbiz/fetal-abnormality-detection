"""Choose the referral threshold on the validation split, favouring sensitivity.

Referral rule (fetalscan.referral): refer when the top class is not normal, or when it is normal
with calibrated confidence below the threshold t. Raising t refers more scans: it can only catch
more abnormal scans, at the cost of referring more normal ones.

Rule fixed in the plan: the smallest t at which at least 97 % of the abnormal validation pictures
are referred (picture-weighted).

Floor added on 2026-12-20, after the rule returned t = 0 on validation and before the test run:
t is at least 0.5. With 16 classes "normal" can be the single most likely class while most of the
probability lies on the anomalies together; below 0.5 the calibrated probability of some anomaly,
1 - P(normal), is larger than P(normal), and a screening tool should then refer. The floor is a
decision boundary, not a value fitted to data, and it can only add referrals.

Writes t into models/release/classifier.json, the trade-off curve to
reports/referral_threshold.json and reports/figures/referral_tradeoff_val.png.
"""

from __future__ import annotations

import argparse

import numpy as np

from fetalscan import plots
from fetalscan.io_utils import read_json, write_json
from fetalscan.metrics import softmax
from fetalscan.paths import FIGURES_DIR, MODELS_DIR, REPORTS_DIR

RELEASE_DIR = MODELS_DIR / "release"
FLOOR = 0.5  # refer whenever P(normal) < 1 - P(normal); see the docstring
FLOOR_REASON = (
    "Below 0.5 the calibrated probability of some anomaly (1 - P(normal)) exceeds P(normal), "
    "even when normal is the single most likely of the 16 classes; a screening tool should refer. "
    "Added after the plan's rule gave 0 on validation, before the test run."
)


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
    by_rule = reaching[0] if reaching else curve[-1]
    final_t = max(by_rule["threshold"], FLOOR)
    chosen = min(curve, key=lambda r: abs(r["threshold"] - final_t))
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
            "rule_threshold": by_rule["threshold"],
            "by_rule": by_rule,
            "floor": FLOOR,
            "floor_reason": FLOOR_REASON,
            "floor_applied": by_rule["threshold"] < FLOOR,
            "chosen": chosen,
            "at_zero_threshold": curve[0],
            "curve": curve,
            "abnormal_val_pictures": float(w[y != normal].sum()),
            "normal_val_pictures": float(w[y == normal].sum()),
        },
    )
    print(f"plan's rule: t = {by_rule['threshold']:.3f}; floor {FLOOR}")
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
    # Label the orange curve where it climbs: just right of and below the point at t = 0.66.
    at = min(curve, key=lambda r: abs(r["threshold"] - 0.66))
    ax.annotate(
        "normal pictures referred",
        (0.67, max(at["normal_referred"] - 0.2, 0.08)),
        color=plots.INK,
        fontsize=9,
    )
    ax.axvline(
        chosen["threshold"], color=plots.INK_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1
    )
    ax.annotate(
        f"chosen t = {chosen['threshold']:.2f}",
        (chosen["threshold"] - 0.012, 0.55),
        ha="right",
        va="center",
        color=plots.INK_2,
        fontsize=9,
    )
    if by_rule["threshold"] != chosen["threshold"]:
        ax.annotate(
            f"97 % rule alone: t = {by_rule['threshold']:.2f}",
            (by_rule["threshold"] + 0.01, 0.12),
            color=plots.INK_2,
            fontsize=8,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Referral threshold on the confidence of a 'normal' suggestion")
    ax.set_ylabel("Share of validation pictures")
    ax.set_title("Referral trade-off on the validation split")
    fig.savefig(FIGURES_DIR / "referral_tradeoff_val.png")


if __name__ == "__main__":
    main()
