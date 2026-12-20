"""Train the plane-type model: which standard axial brain plane does an accepted scan show?

Classes: trans-thalamic, trans-ventricular and trans-cerebellar, from FETAL_PLANES_DB's own
labels (its brain images labelled "Other" are left out). It uses the same patient-level split
and preprocessing cache as the plane check (scripts/build_plane_check_split.py), so no test
patient is seen in training or model choice.

Rule, fixed before training: three seeds; each keeps the epoch with the best validation
macro-F1 (ties: lower validation loss); the seed with the best validation macro-F1 is chosen
(same tie-break). A temperature is then fitted on validation so that the shown confidence is
calibrated. Training draws are class-balanced: each plane is equally likely.

Writes models/plane_type/plane_type.pt and reports/plane_type_val.json. The test patients are
used once, by scripts/evaluate_plane_type.py.
"""

from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from fetalscan.datasets import CachedImages, train_augmentation
from fetalscan.io_utils import write_json
from fetalscan.metrics import classification_summary, confusion, expected_calibration_error, softmax
from fetalscan.models import Classifier
from fetalscan.paths import MODELS_DIR, REPORTS_DIR
from fetalscan.plane_type import PLANES, plane_frame
from fetalscan.train import make_scheduler, predict_logits, seed_everything

ARCH = "mobilenetv3_large"
SEEDS = (0, 1, 2)


def nll(logits: np.ndarray, y: np.ndarray, t: float = 1.0) -> float:
    p = softmax(logits, t)[np.arange(len(y)), y]
    return float(-np.log(np.clip(p, 1e-12, 1)).mean())


def summarise(logits: np.ndarray, y: np.ndarray, t: float = 1.0) -> dict:
    pred = softmax(logits, t).argmax(1)
    s = classification_summary(y, pred, np.ones(len(y)), len(PLANES))
    s["loss"] = nll(logits, y, t)
    return s


def train_seed(seed: int, train, val, args, device) -> dict:
    seed_everything(seed)
    y_train = train["plane_label"].to_numpy()
    counts = np.bincount(y_train, minlength=len(PLANES))
    weights = (1.0 / len(PLANES)) / counts[y_train]
    loader = DataLoader(
        CachedImages("plane_check", train.index.to_numpy(), y_train, train_augmentation()),
        batch_size=args.batch_size,
        sampler=WeightedRandomSampler(
            torch.as_tensor(weights),
            num_samples=args.samples_per_epoch,
            replacement=True,
            generator=torch.Generator().manual_seed(seed),
        ),
        num_workers=4,
        persistent_workers=True,
        pin_memory=True,
        drop_last=True,
    )
    y_val = val["plane_label"].to_numpy()
    val_loader = DataLoader(
        CachedImages("plane_check", val.index.to_numpy(), y_val),
        batch_size=128,
        num_workers=2,
        persistent_workers=True,
    )
    model = Classifier(ARCH, len(PLANES), dropout=0.2, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone_parameters(), "lr": 3e-4},
            {"params": model.head_parameters(), "lr": 1e-3},
        ],
        weight_decay=0.05,
    )
    steps = len(loader)
    scheduler = make_scheduler(optimizer, steps, args.epochs * steps)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss()
    best: dict = {"macro_f1": -1.0, "loss": float("inf")}
    history = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, y, _ in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True).long()
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                loss = criterion(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.detach().item()
        logits = predict_logits(model, val_loader, device)
        s = summarise(logits, y_val)
        row = {
            "epoch": epoch,
            "train_loss": total / steps,
            "val_loss": s["loss"],
            "val_accuracy": s["accuracy"],
            "val_macro_f1": s["macro_f1"],
            "val_recall": s["per_class"]["recall"],
        }
        history.append(row)
        print(
            f"[plane-type] seed {seed} epoch {epoch} loss {row['train_loss']:.3f} "
            f"val loss {s['loss']:.3f} acc {s['accuracy']:.3f} macro-F1 {s['macro_f1']:.3f}",
            flush=True,
        )
        better = s["macro_f1"] > best["macro_f1"] or (
            s["macro_f1"] == best["macro_f1"] and s["loss"] < best["loss"]
        )
        if better:
            best = {
                "macro_f1": s["macro_f1"],
                "loss": s["loss"],
                "epoch": epoch,
                "state_dict": copy.deepcopy(
                    {k: v.detach().cpu() for k, v in model.state_dict().items()}
                ),
                "val_logits": logits,
            }
    return {"seed": seed, "best": best, "history": history}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--samples-per-epoch", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    frame = plane_frame()
    train, val = frame[frame["split"] == "train"], frame[frame["split"] == "val"]
    start = time.perf_counter()
    runs = [train_seed(seed, train, val, args, device) for seed in SEEDS]
    chosen = max(runs, key=lambda r: (r["best"]["macro_f1"], -r["best"]["loss"]))

    y_val = val["plane_label"].to_numpy()
    logits = chosen["best"]["val_logits"]
    res = minimize_scalar(
        lambda log_t: nll(logits, y_val, float(np.exp(log_t))),
        bounds=(np.log(0.05), np.log(20.0)),
        method="bounded",
    )
    t = float(np.exp(res.x))
    ones = np.ones(len(y_val))
    ece_before, _ = expected_calibration_error(softmax(logits), y_val, ones)
    ece_after, diagram = expected_calibration_error(softmax(logits, t), y_val, ones)
    val_summary = summarise(logits, y_val, t)
    pred = softmax(logits, t).argmax(1)

    out_dir = MODELS_DIR / "plane_type"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": ARCH,
            "state_dict": chosen["best"]["state_dict"],
            "config": {"dropout": 0.2},
            "seed": chosen["seed"],
            "epoch": chosen["best"]["epoch"],
            "class_folders": [p[0] for p in PLANES],
            "display_names": [p[1] for p in PLANES],
            "temperature": t,
        },
        out_dir / "plane_type.pt",
    )
    write_json(
        REPORTS_DIR / "plane_type_val.json",
        {
            "produced_by": "scripts/train_plane_type.py",
            "arch": ARCH,
            "classes": [p[1] for p in PLANES],
            "rule": "best validation macro-F1 per seed (ties: lower loss), then the best seed; "
            "temperature fitted on validation",
            "train_images": {
                p[1]: int((train["plane_label"] == i).sum()) for i, p in enumerate(PLANES)
            },
            "val_images": {p[1]: int((y_val == i).sum()) for i, p in enumerate(PLANES)},
            "train_patients": int(train["patient"].nunique()),
            "val_patients": int(val["patient"].nunique()),
            "seeds": [
                {
                    "seed": r["seed"],
                    "best_epoch": r["best"]["epoch"],
                    "val_macro_f1": r["best"]["macro_f1"],
                    "val_loss": r["best"]["loss"],
                    "history": r["history"],
                }
                for r in runs
            ],
            "chosen_seed": chosen["seed"],
            "chosen_epoch": chosen["best"]["epoch"],
            "temperature": t,
            "val_ece_before": ece_before,
            "val_ece_after": ece_after,
            "val_reliability": diagram,
            "val_after_temperature": val_summary,
            "val_confusion": confusion(y_val, pred, ones, len(PLANES)).tolist(),
            "minutes": round((time.perf_counter() - start) / 60, 1),
        },
    )
    print(
        f"[plane-type] chosen seed {chosen['seed']} epoch {chosen['best']['epoch']} "
        f"val macro-F1 {chosen['best']['macro_f1']:.3f}, T {t:.3f}, "
        f"ECE {ece_before:.3f} -> {ece_after:.3f}"
    )


if __name__ == "__main__":
    main()
