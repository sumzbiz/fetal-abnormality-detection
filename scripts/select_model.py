"""Pick the final architecture and checkpoint with the rule fixed before training (plan, M4).

Rule: among architectures whose classifier latency is under 2 s at 4 threads (ONNX Runtime CPU),
take the highest mean validation macro-F1 over seeds. If others are within one SD of it, take the
fastest of those. The final checkpoint is that architecture's best seed (highest validation
macro-F1, then lowest validation loss).

Reads reports/val_comparison.json and reports/latency_candidates.json; writes
reports/selection.json. Validation data only.
"""

from __future__ import annotations

import json

from fetalscan.io_utils import read_json, write_json
from fetalscan.paths import MODELS_DIR, REPORTS_DIR

LATENCY_LIMIT_MS = 2000.0


def main() -> None:
    comparison = read_json(REPORTS_DIR / "val_comparison.json")["architectures"]
    latency = read_json(REPORTS_DIR / "latency_candidates.json")["architectures"]
    eligible = {
        a: r
        for a, r in comparison.items()
        if a in latency and latency[a]["threads_4"]["median_ms"] < LATENCY_LIMIT_MS
    }
    top = max(eligible, key=lambda a: eligible[a]["val_macro_f1_mean"])
    floor = eligible[top]["val_macro_f1_mean"] - eligible[top]["val_macro_f1_sd"]
    contenders = [a for a, r in eligible.items() if r["val_macro_f1_mean"] >= floor]
    chosen = min(contenders, key=lambda a: latency[a]["threads_4"]["median_ms"])

    best_seed, best = None, None
    for seed in comparison[chosen]["seeds"]:
        s = json.loads((MODELS_DIR / "checkpoints" / f"{chosen}_s{seed}_summary.json").read_text())
        key = (s["best_val_macro_f1"], -s["best_val_loss"])
        if best is None or key > best:
            best_seed, best = seed, key
    write_json(
        REPORTS_DIR / "selection.json",
        {
            "produced_by": "scripts/select_model.py",
            "rule": (
                "highest mean validation macro-F1 among architectures under 2 s (4 threads); "
                "if others are within 1 SD of the top, the fastest of those; best seed by "
                "validation macro-F1 then loss"
            ),
            "top_by_val_macro_f1": top,
            "within_one_sd_of_top": contenders,
            "chosen_arch": chosen,
            "chosen_seed": best_seed,
            "checkpoint": f"models/checkpoints/{chosen}_s{best_seed}.pt",
            "chosen_val_macro_f1_mean": comparison[chosen]["val_macro_f1_mean"],
            "chosen_val_macro_f1_sd": comparison[chosen]["val_macro_f1_sd"],
            "chosen_latency_ms_4_threads": latency[chosen]["threads_4"]["median_ms"],
        },
    )
    print(f"top: {top}; within 1 SD: {contenders}; chosen: {chosen} seed {best_seed}")


if __name__ == "__main__":
    main()
