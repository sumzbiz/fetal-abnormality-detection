"""The one-time evaluation on the held-out test split, through the shipped ONNX pipeline.

Run once, after model selection, calibration and the threshold choice (all on validation). It
refuses to run again while reports/test_run.json exists; deleting that file to re-run must be
stated in docs/results.md.

Every test file goes through the app's own code: decode -> preprocess -> plane check ->
classifier (temperature-scaled) -> CAM -> referral rule. Each file is weighted 1/copies of its
picture, and 95 % confidence intervals resample whole cases (cluster bootstrap, 2,000 resamples,
normal and abnormal cases resampled separately).

Measured:
1. 16 classes: accuracy, macro-F1 over the classes with test pictures, per-class
   precision/recall/F1, confusion matrix; classes without test pictures are "not measurable".
2. Normal vs abnormal (abnormal = top class not normal): sensitivity, specificity, ROC-AUC of
   1 - p(normal).
3. The referral rule: referral rate, sensitivity, specificity and missed abnormal pictures.
4. Calibration on test: ECE.
5. Plane check: acceptance of the Roboflow test pictures; on held-out FETAL_PLANES_DB patients,
   brain planes accepted, other planes rejected and AUC.
6. External normal check: how many FETAL_PLANES_DB test brain images (other patients than the
   Roboflow normals) the classifier calls normal.
7. Grad-CAM: share of the heatmap inside the scan area; example grids (git-ignored).
8. Latency of the full pipeline at 2 and 4 threads (4 CPUs).
9. For deck slide 15: the baseline CNN, ResNet-50 and EfficientNet-B0 best-seed checkpoints on
   the same test files (PyTorch, uncalibrated).

Writes reports/test_metrics.json, reports/test_run.json and figures in reports/figures/.

``--rehearse`` runs exactly the same code on the validation split instead, writing to
.cache/rehearsal/ only: it checks that the script runs to the end before the one real run. It
never reads the test split and neither checks nor writes reports/test_run.json.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
from PIL import Image, ImageDraw

from fetalscan import cam as cam_utils
from fetalscan import plots
from fetalscan import preprocess as pp
from fetalscan.datasets_cache import open_cache
from fetalscan.inference import Pipeline, _square_crop
from fetalscan.io_utils import read_json, write_json
from fetalscan.metrics import (
    binary_rates,
    classification_summary,
    cluster_bootstrap,
    confusion,
    expected_calibration_error,
    softmax,
    weighted_auc,
)
from fetalscan.onnx_eval import run_batches, session
from fetalscan.paths import (
    CACHE_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    REPO_ROOT,
    REPORTS_DIR,
    SCAN_FIGURES_DIR,
)
from fetalscan.train import git_state

RELEASE_DIR = MODELS_DIR / "release"
COMPARE = ["baseline_cnn", "resnet50", "efficientnet_b0"]


def run_pipeline_on_files(pipe: Pipeline, test, cache_images) -> dict:
    n = len(test)
    out = {
        "probs": np.zeros((n, len(pipe.classes))),
        "p_brain": np.zeros(n),
        "cam_inside": np.zeros(n),
        "cache_equal": np.zeros(n, dtype=bool),
        "display": [],
        "heat": [],
    }
    for i, r in enumerate(test.itertuples()):
        decoded = pp.decode_image((REPO_ROOT / r.path).read_bytes())
        prep = pp.preprocess_decoded(decoded)
        out["cache_equal"][i] = np.array_equal(prep.image, cache_images[r.Index])
        x = pp.to_model_input(prep.image)[None]
        out["p_brain"][i] = pipe.plane_probability(x)[0]
        logits, features = pipe.classify(x)
        probs = softmax(logits[0], pipe.temperature)
        out["probs"][i] = probs
        raw = cam_utils.class_activation_map(features[0], pipe.head_weight, int(probs.argmax()))
        side = prep.image.shape[0]
        scan = _square_crop(prep.scan_mask.astype(np.uint8) * 255, prep.crop_box, side) > 0
        out["cam_inside"][i] = cam_utils.energy_inside(cam_utils.scale_cam(raw, (side, side)), scan)
        display = _square_crop(prep.work_image, prep.crop_box, 256)
        out["display"].append(display)
        out["heat"].append(cam_utils.scale_cam(raw, (256, 256)))
    return out


def summarise(y, probs, w, threshold, normal=0) -> dict:
    top = probs.argmax(1)
    conf = probs.max(1)
    abnormal = y != normal
    referred = (top != normal) | (conf < threshold)
    flagged = top != normal
    return {
        "classification": classification_summary(y, top, w, probs.shape[1]),
        "normal_vs_abnormal": {
            **binary_rates(abnormal, flagged, w),
            "auc": weighted_auc(abnormal, 1 - probs[:, normal], w),
        },
        "referral": {
            **binary_rates(abnormal, referred, w),
            "referral_rate": float(w[referred].sum() / w.sum()),
            "missed_abnormal_pictures": float(w[abnormal & ~referred].sum()),
            "abnormal_pictures": float(w[abnormal].sum()),
            "normal_pictures": float(w[~abnormal].sum()),
        },
    }


def bootstrap(y, probs, w, groups, threshold, normal=0) -> dict:
    case_abnormal = np.array([y[groups == g][0] != normal for g in groups])

    def stat(rows):
        s = summarise(y[rows], probs[rows], w[rows], threshold, normal)
        return {
            "accuracy": s["classification"]["accuracy"],
            "macro_f1": s["classification"]["macro_f1"],
            "sensitivity": s["normal_vs_abnormal"]["sensitivity"],
            "specificity": s["normal_vs_abnormal"]["specificity"],
            "auc": s["normal_vs_abnormal"]["auc"],
            "referral_sensitivity": s["referral"]["sensitivity"],
            "referral_specificity": s["referral"]["specificity"],
            "referral_rate": s["referral"]["referral_rate"],
        }

    return cluster_bootstrap(groups, stat, n_resamples=2000, seed=0, stratify=case_abnormal)


def plane_check_external(images_fp, fp_test, plane_sess, cls_sess, threshold, temperature) -> dict:
    rows = fp_test.index.to_numpy()
    (plane_logits,) = run_batches(plane_sess, images_fp, rows, ["logits"])
    p_brain = softmax(plane_logits)[:, 1]
    y = fp_test["label"].to_numpy()
    per_plane = {}
    for plane, part in fp_test.assign(p=p_brain).groupby("plane"):
        per_plane[plane] = {"images": len(part), "accepted": float((part["p"] >= threshold).mean())}
    brain_rows = rows[y == 1]
    (logits,) = run_batches(cls_sess, images_fp, brain_rows, ["logits"])
    probs = softmax(logits, temperature)
    return {
        "patients": int(fp_test["patient"].nunique()),
        "brain_images": int((y == 1).sum()),
        "other_images": int((y == 0).sum()),
        "brain_accepted": float((p_brain[y == 1] >= threshold).mean()),
        "other_rejected": float((p_brain[y == 0] < threshold).mean()),
        "auc": weighted_auc(y, p_brain, np.ones(len(y))),
        "per_plane_accepted": per_plane,
        "external_normal_check": {
            "what": (
                "FETAL_PLANES_DB test brain images (trans-thalamic/-cerebellar/-ventricular) from "
                "patients not in the Roboflow data; screening images, mostly normal fetuses"
            ),
            "images": len(brain_rows),
            "called_normal": float((probs.argmax(1) == 0).mean()),
            "top_classes": {
                str(k): int(v)
                for k, v in zip(*np.unique(probs.argmax(1), return_counts=True), strict=True)
            },
        },
    }


def latency(test, threads: int, n_files: int = 20) -> dict:
    pipe = Pipeline(RELEASE_DIR, threads=threads)
    files = [(REPO_ROOT / p).read_bytes() for p in test["path"].iloc[:n_files]]
    for data in files[:3]:
        pipe.analyse(data)
    times = []
    for data in files:
        start = time.perf_counter()
        pipe.analyse(data)
        times.append((time.perf_counter() - start) * 1000)
    return {
        "files": len(files),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
    }


def torch_compare(images, test, folders) -> dict:
    import torch

    from fetalscan.export import load_checkpoint

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y = test["label"].to_numpy()
    w = 1.0 / test["n_copies"].to_numpy(dtype=float)
    out = {}
    for arch in COMPARE:
        summaries = sorted((MODELS_DIR / "checkpoints").glob(f"{arch}_s*_summary.json"))
        if not summaries:
            continue
        best = max(
            (json.loads(p.read_text()) for p in summaries),
            key=lambda s: (s["best_val_macro_f1"], -s["best_val_loss"]),
        )
        model, _ = load_checkpoint(MODELS_DIR / "checkpoints" / f"{arch}_s{best['seed']}.pt")
        model.to(device)
        logits = []
        rows = test.index.to_numpy()
        with torch.no_grad():
            for start in range(0, len(rows), 32):
                x = torch.from_numpy(
                    pp.to_model_input(np.asarray(images[rows[start : start + 32]]))
                )
                logits.append(model(x.to(device)).float().cpu().numpy())
        probs = softmax(np.concatenate(logits))
        s = summarise(y, probs, w, threshold=0.0)
        out[arch] = {
            "seed": best["seed"],
            "val_macro_f1": best["best_val_macro_f1"],
            "accuracy": s["classification"]["accuracy"],
            "macro_f1": s["classification"]["macro_f1"],
            "sensitivity": s["normal_vs_abnormal"]["sensitivity"],
            "specificity": s["normal_vs_abnormal"]["specificity"],
            "auc": s["normal_vs_abnormal"]["auc"],
        }
    return out


def gradcam_grid(test, res, names, probs, path) -> None:
    y = test["label"].to_numpy()
    top = probs.argmax(1)
    picks = []
    for c in sorted(set(y)):
        seen: set = set()
        for want_correct in (True, False):
            k = 0
            for i in np.flatnonzero(y == c):
                if (top[i] == c) != want_correct or test["image_id"].iloc[i] in seen:
                    continue
                picks.append(i)
                seen.add(test["image_id"].iloc[i])
                k += 1
                if k == 2:
                    break
    tile, label_h, cols = 200, 30, 6
    rows = (len(picks) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * (tile + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, i in enumerate(picks):
        img = cam_utils.overlay(res["display"][i], res["heat"][i], strength=0.55)
        x, yy = (k % cols) * tile, (k // cols) * (tile + label_h)
        sheet.paste(Image.fromarray(img).resize((tile, tile)), (x, yy + label_h))
        ok = "correct" if top[i] == y[i] else "WRONG"
        conf = f" {probs[i].max():.0%}"
        room = 34 - len(ok) - 2 - len(conf)
        name = names[top[i]] if len(names[top[i]]) <= room else names[top[i]][: room - 1] + "."
        draw.text((x + 3, yy + 2), f"true: {names[y[i]]}"[:34], fill=(0, 0, 0))
        draw.text((x + 3, yy + 15), f"{ok}: {name}{conf}", fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def share_label(v: float) -> str:
    return "<1%" if v < 0.005 else f"{v:.0%}"


def count_label(v: float) -> str:
    if v < 0.05:
        return "<0.1"
    return f"{v:.0f}" if v >= 0.5 and abs(v - round(v)) < 0.05 else f"{v:.1f}"


def figures(summary, names, y, probs, w, boot, fig_dir: Path, split: str = "test") -> None:
    plots.setup()
    fig_dir.mkdir(parents=True, exist_ok=True)
    k = len(names)
    cm = np.array(summary["classification"]["confusion"])
    support = cm.sum(axis=1)
    share = np.divide(cm, support[:, None], out=np.zeros_like(cm), where=support[:, None] > 0)
    fig, ax = plots.plt.subplots(figsize=(9.6, 8.4))
    ax.imshow(share, cmap=plots.BLUES, vmin=0, vmax=1)
    for i in range(k):
        if support[i] == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f2f2f2", zorder=2)
            ax.text(
                k / 2,
                i,
                f"no {split} pictures: not measurable",
                ha="center",
                va="center",
                fontsize=8,
                color=plots.INK_2,
                zorder=3,
            )
            continue
        for j in range(k):
            if cm[i, j] > 0:
                ax.text(
                    j,
                    i,
                    share_label(share[i, j]),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="#ffffff" if share[i, j] > 0.55 else plots.INK,
                )
    ax.set_xticks(range(k), names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(k), [f"{n} ({support[i]:.0f})" for i, n in enumerate(names)], fontsize=8)
    ax.grid(False)
    ax.set_xlabel("Model suggestion")
    ax.set_ylabel(f"True class ({split} pictures)")
    ax.set_title(f"Confusion matrix ({split}): share of each true class's pictures")
    fig.savefig(fig_dir / f"confusion_matrix_{split}.png")
    plots.plt.close(fig)

    # The same matrix as counts. Each file weighs 1 / copies of its picture, so a picture whose
    # copies were suggested differently splits its one count between cells (hence decimals).
    fig, ax = plots.plt.subplots(figsize=(9.6, 8.4))
    ax.imshow(share, cmap=plots.BLUES, vmin=0, vmax=1)
    for i in range(k):
        if support[i] == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f2f2f2", zorder=2)
            ax.text(
                k / 2,
                i,
                f"no {split} pictures: not measurable",
                ha="center",
                va="center",
                fontsize=8,
                color=plots.INK_2,
                zorder=3,
            )
            continue
        for j in range(k):
            if cm[i, j] > 0:
                v = cm[i, j]
                ax.text(
                    j,
                    i,
                    count_label(v),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="#ffffff" if share[i, j] > 0.55 else plots.INK,
                )
    ax.set_xticks(range(k), names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(k), [f"{n} ({support[i]:.0f})" for i, n in enumerate(names)], fontsize=8)
    ax.grid(False)
    ax.set_xlabel("Model suggestion")
    ax.set_ylabel(f"True class ({split} pictures)")
    ax.set_title(f"Confusion matrix ({split}): picture counts (colour = share of the row)")
    fig.savefig(fig_dir / f"confusion_matrix_counts_{split}.png")
    plots.plt.close(fig)

    from sklearn.metrics import roc_curve

    abnormal = (y != 0).astype(int)
    fpr, tpr, _ = roc_curve(abnormal, 1 - probs[:, 0], sample_weight=w)
    auc = summary["normal_vs_abnormal"]["auc"]
    ci = boot.get("auc", [float("nan"), float("nan")])
    fig, ax = plots.plt.subplots(figsize=(4.8, 4.6))
    ax.plot([0, 1], [0, 1], color=plots.INK_2, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.plot(fpr, tpr, color=plots.SERIES_1, linewidth=2, drawstyle="steps-post")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_title(
        f"Normal vs abnormal on {split}: AUC {auc:.2f} ({ci[0]:.2f}-{ci[1]:.2f})", fontsize=10
    )
    fig.savefig(fig_dir / f"roc_{split}.png")
    plots.plt.close(fig)

    recall = summary["classification"]["per_class"]["recall"]
    sup = summary["classification"]["per_class"]["support_pictures"]
    fig, ax = plots.plt.subplots(figsize=(7.4, 6.2))
    for i in range(k):
        yy = k - 1 - i
        if sup[i] > 0:
            ax.barh(yy, recall[i], height=0.5, color=plots.SERIES_1, zorder=2)
            ax.text(recall[i] + 0.01, yy, f"{recall[i]:.0%}", va="center", fontsize=8)
        else:
            ax.text(
                0.01,
                yy,
                f"not measurable (no {split} pictures)",
                va="center",
                fontsize=8,
                color=plots.INK_2,
            )
    ax.set_yticks(range(k), [f"{names[i]} ({sup[i]:.0f})" for i in reversed(range(k))], fontsize=8)
    ax.set_xlim(0, 1.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Recall (share of the class's {split} pictures suggested correctly)")
    ax.set_title(f"Per-class recall on {split} (number of {split} pictures in brackets)")
    fig.savefig(fig_dir / f"per_class_recall_{split}.png")
    plots.plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--rehearse",
        action="store_true",
        help="run the same code on the validation split into .cache/rehearsal/ (no test data)",
    )
    args = parser.parse_args()
    split = "val" if args.rehearse else "test"
    out_dir = CACHE_DIR / "rehearsal" if args.rehearse else REPORTS_DIR
    fig_dir = out_dir / "figures" if args.rehearse else FIGURES_DIR
    scan_fig_dir = out_dir / "figures" if args.rehearse else SCAN_FIGURES_DIR
    marker = REPORTS_DIR / "test_run.json"
    if not args.rehearse and marker.exists():
        raise SystemExit(f"The test split was already evaluated ({marker}). It is evaluated once.")
    meta = read_json(RELEASE_DIR / "classifier.json")
    plane_meta = read_json(RELEASE_DIR / "plane_check.json")
    if not (meta.get("calibrated") and meta.get("threshold_chosen")):
        raise SystemExit("Calibrate and choose the threshold on validation first.")
    folders = [c["folder"] for c in meta["classes"]]
    names = [c["display_name"] for c in meta["classes"]]
    threshold = float(meta["referral_threshold"])
    started = datetime.now().isoformat(timespec="seconds")
    if not args.rehearse:
        write_json(
            marker,
            {"status": "started", "started": started, "model_version": meta["model_version"]},
        )

    images, index = open_cache("roboflow")
    test = index[index["split"] == split]
    pipe = Pipeline(RELEASE_DIR, threads=8)
    res = run_pipeline_on_files(pipe, test, images)
    y = test["label"].to_numpy()
    w = 1.0 / test["n_copies"].to_numpy(dtype=float)
    groups = test["group"].to_numpy()
    probs = res["probs"]

    summary = summarise(y, probs, w, threshold)
    summary["classification"]["confusion"] = confusion(y, probs.argmax(1), w, len(names)).tolist()
    boot = bootstrap(y, probs, w, groups, threshold)
    ece, diagram = expected_calibration_error(probs, y, w)
    abnormal = y != 0
    referred = (probs.argmax(1) != 0) | (probs.max(1) < threshold)
    missed_by_class = {}
    for c in np.unique(y[abnormal & ~referred]):
        sel = (y == c) & abnormal & ~referred
        missed_by_class[folders[c]] = float(w[sel].sum())
    accepted = res["p_brain"] >= pipe.plane_threshold

    images_fp, fp = open_cache("plane_check")
    fp_test = fp[fp["split"] == split]
    external = plane_check_external(
        images_fp,
        fp_test,
        session(RELEASE_DIR / "plane_check.onnx"),
        session(RELEASE_DIR / "classifier.onnx"),
        pipe.plane_threshold,
        pipe.temperature,
    )

    psutil.Process().cpu_affinity(list(range(min(4, psutil.cpu_count()))))
    lat = {"threads_2": latency(test, 2), "threads_4": latency(test, 4)}
    psutil.Process().cpu_affinity(list(range(psutil.cpu_count())))

    compare = torch_compare(images, test, folders)
    gradcam_grid(test, res, names, probs, scan_fig_dir / f"gradcam_{split}_grid.png")

    per_class = summary["classification"]["per_class"]
    metrics = {
        "produced_by": "scripts/evaluate.py"
        + (" --rehearse (validation split)" if args.rehearse else ""),
        "split": split,
        "evaluated": started,
        "model_version": meta["model_version"],
        "arch": meta["arch"],
        "temperature": meta["temperature"],
        "referral_threshold": threshold,
        "plane_check_version": plane_meta["model_version"],
        "test_files": len(test),
        "test_pictures": int(test["image_id"].nunique()),
        "test_cases": int(test["group"].nunique()),
        "weighting": "each file 1 / copies of its picture (every picture counts once)",
        "cache_matches_pipeline_files": int(res["cache_equal"].sum()),
        "classes": [
            {
                "folder": f,
                "display_name": n,
                "test_pictures": per_class["support_pictures"][i],
                "measurable": per_class["support_pictures"][i] > 0,
                "precision": per_class["precision"][i]
                if per_class["support_pictures"][i] > 0
                else None,
                "recall": per_class["recall"][i] if per_class["support_pictures"][i] > 0 else None,
                "f1": per_class["f1"][i] if per_class["support_pictures"][i] > 0 else None,
            }
            for i, (f, n) in enumerate(zip(folders, names, strict=True))
        ],
        "accuracy": summary["classification"]["accuracy"],
        "macro_f1": summary["classification"]["macro_f1"],
        "macro_f1_classes": [folders[c] for c in summary["classification"]["classes_in_macro_f1"]],
        "confusion_pictures": summary["classification"]["confusion"],
        "normal_vs_abnormal": summary["normal_vs_abnormal"],
        "referral": {**summary["referral"], "missed_by_class": missed_by_class},
        "ci95": boot,
        "ece_test": ece,
        "reliability_test": diagram,
        "plane_check": {
            "threshold": pipe.plane_threshold,
            "roboflow_test_accepted": float(w[accepted].sum() / w.sum()),
            "roboflow_test_rejected_pictures": float(w[~accepted].sum()),
            "fetal_planes_db_test": external,
        },
        "gradcam": {
            "energy_inside_scan_mean": float(np.average(res["cam_inside"], weights=w)),
            "energy_inside_scan_min": float(res["cam_inside"].min()),
            "files_with_at_least_90_percent_inside": float(
                w[res["cam_inside"] >= 0.9].sum() / w.sum()
            ),
            "note": (
                "No lesion or skull annotations exist in this dataset, so whether heatmaps fall on "
                "the lesion cannot be measured; this checks only that they stay on the scan."
            ),
        },
        "latency_full_pipeline": lat,
        "comparison_models": compare,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / f"{split}_metrics.json", metrics)
    figures(summary, names, y, probs, w, boot, fig_dir, split)
    if args.rehearse:
        print(f"Rehearsal on the validation split finished; outputs in {out_dir}")
        return
    write_json(
        marker,
        {
            "status": "done",
            "started": started,
            "finished": datetime.now().isoformat(timespec="seconds"),
            "model_version": meta["model_version"],
            "classifier_onnx_sha256": meta["onnx_sha256"],
            "plane_check_onnx_sha256": plane_meta["onnx_sha256"],
            **git_state(),
            "test_files": len(test),
        },
    )
    print(json.dumps({k: metrics[k] for k in ("accuracy", "macro_f1")}, indent=1))
    print(
        "normal vs abnormal:",
        summary["normal_vs_abnormal"],
        "CI:",
        {k: boot[k] for k in ("sensitivity", "specificity", "auc")},
    )
    print("referral:", summary["referral"])
    print(
        "plane check:",
        metrics["plane_check"]["roboflow_test_accepted"],
        external["brain_accepted"],
        external["other_rejected"],
    )
    print("external normal check:", external["external_normal_check"]["called_normal"])
    print("latency:", lat)
    print("compare:", compare)


if __name__ == "__main__":
    main()
