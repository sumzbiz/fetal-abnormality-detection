"""Metrics shared by training, model selection and the one-time test evaluation (no torch).

Every test picture exists as several copies (Roboflow augmentations), and the number of copies
differs by class (about 3 for normal, about 14 for anomalies). Each file is therefore weighted by
1 / (copies of its picture), so every picture counts once: these are "picture-weighted" metrics.
Confidence intervals resample whole case groups (cluster bootstrap), because copies and pictures
of one case are not independent.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

# scikit-learn is imported inside the functions that need it: the shipped app imports this module
# for ``softmax`` only and does not install scikit-learn.


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z -= z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def present_labels(y_true: np.ndarray, weights: np.ndarray | None = None) -> list[int]:
    w = np.ones(len(y_true)) if weights is None else weights
    return sorted(int(c) for c in np.unique(y_true[w > 0]))


def confusion(y_true, y_pred, weights, num_classes: int) -> np.ndarray:
    m = np.zeros((num_classes, num_classes))
    np.add.at(m, (np.asarray(y_true), np.asarray(y_pred)), np.asarray(weights, dtype=float))
    return m


def classification_summary(y_true, y_pred, weights, num_classes: int) -> dict:
    """Accuracy, macro-F1 over the classes present, and per-class precision/recall/F1/support."""
    from sklearn.metrics import precision_recall_fscore_support

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    weights = np.asarray(weights, dtype=float)
    labels = present_labels(y_true, weights)
    p, r, f, s = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        average=None,
        sample_weight=weights,
        zero_division=0,
    )
    accuracy = float(weights[y_true == y_pred].sum() / weights.sum())
    return {
        "accuracy": accuracy,
        "macro_f1": float(np.mean([f[c] for c in labels])),
        "classes_in_macro_f1": labels,
        "per_class": {
            "precision": p.tolist(),
            "recall": r.tolist(),
            "f1": f.tolist(),
            "support_pictures": s.tolist(),
        },
    }


def expected_calibration_error(probs, y_true, weights, bins: int = 15) -> tuple[float, dict]:
    """Top-label ECE with equal-width bins; also returns the reliability-diagram data."""
    probs, y_true = np.asarray(probs), np.asarray(y_true)
    weights = np.asarray(weights, dtype=float)
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    total = weights.sum()
    ece = 0.0
    diagram = {"bin_lower": [], "bin_upper": [], "confidence": [], "accuracy": [], "weight": []}
    for b in range(bins):
        sel = which == b
        wb = weights[sel].sum()
        if wb <= 0:
            continue
        acc = float((weights[sel] * correct[sel]).sum() / wb)
        avg_conf = float((weights[sel] * conf[sel]).sum() / wb)
        ece += wb / total * abs(acc - avg_conf)
        diagram["bin_lower"].append(float(edges[b]))
        diagram["bin_upper"].append(float(edges[b + 1]))
        diagram["confidence"].append(avg_conf)
        diagram["accuracy"].append(acc)
        diagram["weight"].append(float(wb))
    return float(ece), diagram


def binary_rates(is_abnormal, flagged, weights) -> dict:
    """Sensitivity (abnormal flagged) and specificity (normal not flagged), picture-weighted."""
    is_abnormal = np.asarray(is_abnormal, dtype=bool)
    flagged = np.asarray(flagged, dtype=bool)
    weights = np.asarray(weights, dtype=float)
    pos, neg = weights[is_abnormal].sum(), weights[~is_abnormal].sum()
    sens = float(weights[is_abnormal & flagged].sum() / pos) if pos > 0 else float("nan")
    spec = float(weights[~is_abnormal & ~flagged].sum() / neg) if neg > 0 else float("nan")
    return {"sensitivity": sens, "specificity": spec}


def weighted_auc(is_abnormal, score, weights) -> float:
    from sklearn.metrics import roc_auc_score

    is_abnormal = np.asarray(is_abnormal, dtype=int)
    if len(np.unique(is_abnormal)) < 2:
        return float("nan")
    return float(roc_auc_score(is_abnormal, score, sample_weight=weights))


def cluster_bootstrap(
    groups: Sequence,
    statistic: Callable[[np.ndarray], dict[str, float]],
    n_resamples: int = 2000,
    seed: int = 0,
    stratify: Sequence | None = None,
) -> dict[str, list[float]]:
    """95 % percentile intervals, resampling whole groups (within strata if given).

    ``statistic`` gets an array of row indices (rows of resampled groups, repeated as drawn) and
    returns named values.
    """
    groups = np.asarray(groups)
    strata = np.zeros(len(groups), dtype=int) if stratify is None else np.asarray(stratify)
    rng = np.random.default_rng(seed)
    by_stratum: dict = {}
    for g, s in zip(groups, strata, strict=True):
        by_stratum.setdefault(s, set()).add(g)
    by_stratum = {s: sorted(gs) for s, gs in by_stratum.items()}
    rows_of = {g: np.flatnonzero(groups == g) for g in np.unique(groups)}
    draws: dict[str, list[float]] = {}
    for _ in range(n_resamples):
        rows = []
        for gs in by_stratum.values():
            for g in rng.choice(len(gs), size=len(gs), replace=True):
                rows.append(rows_of[gs[g]])
        values = statistic(np.concatenate(rows))
        for k, v in values.items():
            draws.setdefault(k, []).append(v)
    out = {}
    for k, v in draws.items():
        arr = np.asarray(v, dtype=float)
        arr = arr[~np.isnan(arr)]
        out[k] = (
            [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))] if arr.size else []
        )
    return out
