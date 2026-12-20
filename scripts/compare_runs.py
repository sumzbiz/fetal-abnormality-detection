"""Validation comparison of every trained architecture (mean and SD over seeds).

Reads models/checkpoints/<arch>_s<seed>_summary.json (written at the end of each training run;
the same numbers are logged to MLflow) and writes:
- reports/val_comparison.json: per architecture, seeds, validation macro-F1 and accuracy
  (mean, SD), best epoch, training time, peak GPU memory, and mean per-class recall;
- reports/figures/val_macro_f1.png: validation macro-F1 by architecture, each seed as a dot.

Only validation data is used; nothing here reads the test split.
"""

from __future__ import annotations

import json

import numpy as np

from fetalscan import plots
from fetalscan.io_utils import read_yaml, write_json
from fetalscan.models import DISPLAY_NAMES
from fetalscan.paths import CONFIGS_DIR, FIGURES_DIR, MODELS_DIR, REPORTS_DIR


def sd(values: list[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def main() -> None:
    folders = list(read_yaml(CONFIGS_DIR / "data.yaml")["classes"])
    runs: dict[str, list[dict]] = {}
    for path in sorted((MODELS_DIR / "checkpoints").glob("*_summary.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        runs.setdefault(s["arch"], []).append(s)
    if not runs:
        raise SystemExit("No finished runs: train first (scripts/sweep.py).")
    table = {}
    for arch, rs in runs.items():
        rs = sorted(rs, key=lambda r: r["seed"])
        f1 = [r["best_val_macro_f1"] for r in rs]
        acc = [r["best_val_accuracy"] for r in rs]
        support = rs[0]["val"]["per_class"]["support_pictures"]
        recall = np.mean([r["val"]["per_class"]["recall"] for r in rs], axis=0)
        table[arch] = {
            "display_name": DISPLAY_NAMES[arch],
            "seeds": [r["seed"] for r in rs],
            "val_macro_f1": f1,
            "val_macro_f1_mean": float(np.mean(f1)),
            "val_macro_f1_sd": sd(f1),
            "val_accuracy_mean": float(np.mean(acc)),
            "val_accuracy_sd": sd(acc),
            "best_epoch_mean": float(np.mean([r["best_epoch"] for r in rs])),
            "train_minutes_mean": float(np.mean([r["train_seconds"] for r in rs]) / 60),
            "peak_gpu_memory_gb_max": float(max(r["peak_gpu_memory_gb"] for r in rs)),
            "val_recall_mean": {
                f: float(r) for f, r, s in zip(folders, recall, support, strict=True) if s > 0
            },
        }
    order = sorted(table, key=lambda a: -table[a]["val_macro_f1_mean"])
    write_json(
        REPORTS_DIR / "val_comparison.json",
        {
            "produced_by": "scripts/compare_runs.py",
            "note": (
                "Validation split only (33 pictures; macro-F1 over the 10 classes with validation "
                "pictures; picture-weighted). Mean and sample SD over seeds."
            ),
            "order": order,
            "architectures": table,
        },
    )

    plots.setup()
    fig, ax = plots.plt.subplots(figsize=(7.2, 0.55 * len(order) + 1.2))
    for i, arch in enumerate(reversed(order)):
        row = table[arch]
        ax.barh(i, row["val_macro_f1_mean"], height=0.42, color=plots.SERIES_1, zorder=2)
        mean, spread = row["val_macro_f1_mean"], row["val_macro_f1_sd"]
        ax.plot([mean - spread, mean + spread], [i, i], color=plots.INK, linewidth=1.5, zorder=2.5)
        ax.scatter(
            row["val_macro_f1"],
            [i] * len(row["val_macro_f1"]),
            s=22,
            color=plots.INK,
            zorder=3,
            edgecolor=plots.SURFACE,
            linewidth=1.2,
        )
        ax.annotate(
            f"{mean:.3f} ± {spread:.3f}",
            (max([*row["val_macro_f1"], mean + spread]) + 0.025, i),
            va="center",
            color=plots.INK,
            fontsize=9,
        )
    ax.set_yticks(range(len(order)), [table[a]["display_name"] for a in reversed(order)])
    top = max(max([*table[a]["val_macro_f1"]]) for a in order)
    ax.set_xlim(0, max(0.5, round(top + 0.2, 1)))  # room for the labels; bars start at 0
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Validation macro-F1 (bar: mean of 3 seeds; dots: each seed; line: ± 1 SD)")
    ax.set_title("Model comparison on the validation split")
    fig.savefig(FIGURES_DIR / "val_macro_f1.png")
    print(f"{'architecture':28s} {'val macro-F1':>16s} {'val accuracy':>16s} {'min':>6s}")
    for arch in order:
        r = table[arch]
        print(
            f"{r['display_name']:28s} {r['val_macro_f1_mean']:.3f} ± {r['val_macro_f1_sd']:.3f}  "
            f"{r['val_accuracy_mean']:.3f} ± {r['val_accuracy_sd']:.3f}  {r['train_minutes_mean']:5.1f}"
        )


if __name__ == "__main__":
    main()
