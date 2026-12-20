"""Train the plane check: "axial fetal brain plane" vs "anything else".

Positives: FETAL_PLANES_DB trans-thalamic, trans-cerebellar and trans-ventricular images, plus the
Roboflow *training* pictures (all 16 classes are brain planes; adding them keeps the check from
rejecting anomalous brains or Roboflow-style crops). Negatives: FETAL_PLANES_DB abdomen, femur,
thorax, maternal cervix and other planes. Patient-level splits come from
scripts/build_plane_check_split.py; Roboflow validation and test pictures are never trained on.

Each draw picks a negative with probability 0.5, an FETAL_PLANES_DB brain image with 0.25 and a
Roboflow picture with 0.25 (every picture equally likely). The epoch with the best FETAL_PLANES_DB
validation AUC is kept. The acceptance threshold is the largest value that still accepts at least
99 % of the validation brain images from *both* sources.

Writes models/plane_check/plane_check.pt and reports/plane_check_val.json.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from fetalscan.datasets import CachedImages, train_augmentation
from fetalscan.datasets_cache import open_cache
from fetalscan.io_utils import write_json
from fetalscan.metrics import softmax, weighted_auc
from fetalscan.models import Classifier
from fetalscan.paths import MODELS_DIR, REPORTS_DIR
from fetalscan.train import make_scheduler, seed_everything

ARCH = "mobilenetv3_large"
ACCEPT = 0.99


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cum = np.cumsum(w) / w.sum()
    return float(v[min(np.searchsorted(cum, q, side="left"), len(v) - 1)])


@torch.no_grad()
def brain_probability(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    for x, _, _ in loader:
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            out.append(model(x.to(device)).float().cpu().numpy())
    return softmax(np.concatenate(out))[:, 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--samples-per-epoch", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    _, fp = open_cache("plane_check")
    _, rf = open_cache("roboflow")
    fp_train, fp_val = fp[fp["split"] == "train"], fp[fp["split"] == "val"]
    rf_train, rf_val = rf[rf["split"] == "train"], rf[rf["split"] == "val"]

    aug = train_augmentation()
    train_set = ConcatDataset(
        [
            CachedImages("plane_check", fp_train.index.to_numpy(), fp_train["label"], aug),
            CachedImages("roboflow", rf_train.index.to_numpy(), np.ones(len(rf_train)), aug),
        ]
    )
    is_brain = fp_train["label"].to_numpy() == 1
    w_fp = np.where(is_brain, 0.25 / is_brain.sum(), 0.5 / (~is_brain).sum())
    inv = 1.0 / rf_train["n_copies"].to_numpy(dtype=float)
    w_rf = 0.25 * inv / inv.sum()
    sampler = WeightedRandomSampler(
        torch.as_tensor(np.concatenate([w_fp, w_rf])),
        num_samples=args.samples_per_epoch,
        replacement=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=4,
        persistent_workers=True,
        pin_memory=True,
        drop_last=True,
    )
    fp_val_loader = DataLoader(
        CachedImages("plane_check", fp_val.index.to_numpy(), fp_val["label"]),
        batch_size=128,
        num_workers=2,
        persistent_workers=True,
    )
    rf_val_loader = DataLoader(
        CachedImages("roboflow", rf_val.index.to_numpy(), np.ones(len(rf_val))), batch_size=128
    )

    model = Classifier(ARCH, 2, dropout=0.2, pretrained=True).to(device)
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
    out_dir = MODELS_DIR / "plane_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    best = {"auc": -1.0}
    history = []
    start = time.perf_counter()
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
        p_fp = brain_probability(model, fp_val_loader, device)
        p_rf = brain_probability(model, rf_val_loader, device)
        y_fp = fp_val["label"].to_numpy()
        auc = weighted_auc(y_fp, p_fp, np.ones(len(y_fp)))
        w_rfv = 1.0 / rf_val["n_copies"].to_numpy(dtype=float)
        threshold = min(
            weighted_quantile(p_rf, w_rfv, 1 - ACCEPT),
            weighted_quantile(p_fp[y_fp == 1], np.ones((y_fp == 1).sum()), 1 - ACCEPT),
        )
        row = {
            "epoch": epoch,
            "train_loss": total / steps,
            "fpdb_val_auc": auc,
            "threshold": threshold,
            "fpdb_val_brain_accepted": float((p_fp[y_fp == 1] >= threshold).mean()),
            "fpdb_val_other_rejected": float((p_fp[y_fp == 0] < threshold).mean()),
            "roboflow_val_accepted": float(w_rfv[p_rf >= threshold].sum() / w_rfv.sum()),
        }
        history.append(row)
        print(
            f"[plane] epoch {epoch} loss {row['train_loss']:.3f} AUC {auc:.4f} t {threshold:.3f} "
            f"brain acc {row['fpdb_val_brain_accepted']:.3f} other rej "
            f"{row['fpdb_val_other_rejected']:.3f} roboflow acc {row['roboflow_val_accepted']:.3f}",
            flush=True,
        )
        if auc >= best["auc"]:
            best = {"auc": auc, **row}
            torch.save(
                {
                    "arch": ARCH,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "config": {"dropout": 0.2},
                    "seed": args.seed,
                    "epoch": epoch,
                    "class_folders": ["other", "brain"],
                    "threshold": threshold,
                },
                out_dir / "plane_check.pt",
            )
    write_json(
        REPORTS_DIR / "plane_check_val.json",
        {
            "produced_by": "scripts/train_plane_check.py",
            "arch": ARCH,
            "accept_target": ACCEPT,
            "train_images": {
                "fpdb_brain": int(is_brain.sum()),
                "fpdb_other": int((~is_brain).sum()),
                "roboflow_files": len(rf_train),
            },
            "val_images": {
                "fpdb_brain": int((fp_val["label"] == 1).sum()),
                "fpdb_other": int((fp_val["label"] == 0).sum()),
                "roboflow_pictures": int(rf_val["image_id"].nunique()),
            },
            "best": best,
            "history": history,
            "minutes": round((time.perf_counter() - start) / 60, 1),
        },
    )
    print(
        f"[plane] best epoch {best['epoch']} AUC {best['auc']:.4f} threshold {best['threshold']:.3f}"
    )


if __name__ == "__main__":
    main()
