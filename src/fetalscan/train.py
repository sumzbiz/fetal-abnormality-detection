"""Training one 16-class classifier (one architecture, one seed), logged to MLflow.

Only the training and validation splits are read here; the test split is evaluated once, later,
by scripts/evaluate.py. Early stopping and model selection use the validation macro-F1
(picture-weighted, over the classes that have validation pictures; see fetalscan.metrics).

Sampling and loss: every training *picture* is equally likely to be drawn (a file is drawn with
probability proportional to 1 / copies of its picture), and the cross-entropy is class-weighted
with weights proportional to 1 / (pictures in the class) ** ``class_weight_power`` (0.5 by
default), normalised so the average weight per training picture is 1.
"""

from __future__ import annotations

import math
import random
import subprocess
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from fetalscan.datasets import CachedImages, train_augmentation
from fetalscan.datasets_cache import open_cache
from fetalscan.io_utils import read_yaml, write_json
from fetalscan.metrics import classification_summary, confusion, softmax
from fetalscan.models import Classifier
from fetalscan.paths import CONFIGS_DIR, MODELS_DIR, REPO_ROOT

EXPERIMENT = "fetal-brain-16-class"
CHECKPOINT_DIR = MODELS_DIR / "checkpoints"


def class_names() -> tuple[list[str], list[str]]:
    """(folder names, display names) in model output order."""
    classes = read_yaml(CONFIGS_DIR / "data.yaml")["classes"]
    return list(classes), list(classes.values())


def setup_mlflow(experiment: str = EXPERIMENT) -> None:
    mlflow.set_tracking_uri(f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(REPO_ROOT / "mlruns").as_uri())
    mlflow.set_experiment(experiment)


def git_state() -> dict[str, str]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    return {
        "git_commit": run("rev-parse", "HEAD"),
        "git_dirty": str(bool(run("status", "--porcelain"))),
    }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 (libraries may still use the legacy global generator)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(train: pd.DataFrame, num_classes: int, power: float) -> np.ndarray:
    pictures = (
        train.drop_duplicates("image_id")["label"]
        .value_counts()
        .reindex(range(num_classes), fill_value=0)
        .to_numpy(dtype=float)
    )
    w = np.zeros(num_classes)
    w[pictures > 0] = pictures[pictures > 0] ** -power
    return w * pictures.sum() / (w * pictures).sum()


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    out = []
    for x, _, _ in loader:
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            logits = model(x.to(device, non_blocking=True))
        out.append(logits.float().cpu().numpy())
    return np.concatenate(out)


def split_metrics(logits: np.ndarray, frame: pd.DataFrame, num_classes: int) -> dict:
    y = frame["label"].to_numpy()
    w = 1.0 / frame["n_copies"].to_numpy(dtype=float)
    probs = softmax(logits)
    summary = classification_summary(y, probs.argmax(1), w, num_classes)
    nll = -np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0))
    summary["loss"] = float((w * nll).sum() / w.sum())
    summary["confusion_pictures"] = confusion(y, probs.argmax(1), w, num_classes).tolist()
    return summary


def make_scheduler(optimizer, warmup_steps: int, total_steps: int, floor: float = 0.01):
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_one(config: dict, seed: int, run_name: str | None = None) -> dict:
    """Train with ``config`` (see configs/train/*.yaml); returns the best validation summary."""
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    folders, _ = class_names()
    num_classes = len(folders)
    _, index = open_cache("roboflow")
    train_df = index[index["split"] == "train"]
    val_df = index[index["split"] == "val"]
    arch = config["arch"]

    train_set = CachedImages(
        "roboflow", train_df.index.to_numpy(), train_df["label"], train_augmentation()
    )
    val_set = CachedImages("roboflow", val_df.index.to_numpy(), val_df["label"])
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(
        torch.as_tensor(1.0 / train_df["n_copies"].to_numpy(dtype=float)),
        num_samples=len(train_df),
        replacement=True,
        generator=generator,
    )
    workers = int(config.get("num_workers", 4))
    common = {
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(
        train_set, batch_size=config["batch_size"], sampler=sampler, drop_last=True, **common
    )
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False)  # small: main process

    model = Classifier(arch, num_classes, config["dropout"], config["pretrained"]).to(device)
    weights = class_weights(train_df, num_classes, config["class_weight_power"])
    criterion = nn.CrossEntropyLoss(
        weight=torch.as_tensor(weights, dtype=torch.float32, device=device),
        label_smoothing=config.get("label_smoothing", 0.0),
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone_parameters(), "lr": config["lr_backbone"]},
            {"params": model.head_parameters(), "lr": config["lr_head"]},
        ],
        weight_decay=config["weight_decay"],
    )
    steps_per_epoch = len(train_loader)
    scheduler = make_scheduler(
        optimizer, config["warmup_epochs"] * steps_per_epoch, config["epochs"] * steps_per_epoch
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{arch}_s{seed}"
    best: dict = {"macro_f1": -1.0, "loss": float("inf"), "epoch": -1}
    history = []
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    setup_mlflow()
    with mlflow.start_run(run_name=run_name or stem) as run:
        mlflow.set_tags({"arch": arch, "seed": str(seed), **git_state()})
        mlflow.log_params(
            {
                **config,
                "seed": seed,
                "train_files": len(train_df),
                "train_pictures": train_df["image_id"].nunique(),
                "val_files": len(val_df),
                "val_pictures": val_df["image_id"].nunique(),
            }
        )
        for epoch in range(config["epochs"]):
            epoch_start = time.perf_counter()
            frozen = epoch < config.get("freeze_epochs", 0)
            for p in model.backbone_parameters():
                p.requires_grad_(not frozen)
            model.train()
            if frozen:
                model.backbone.eval()  # keep the pretrained batch-norm statistics while frozen
            total, count = 0.0, 0
            for x, y, _ in train_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(
                    device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
                ):
                    loss = criterion(model(x), y)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                total += loss.detach().item() * len(y)
                count += len(y)
            val_logits = predict_logits(model, val_loader, device)
            val = split_metrics(val_logits, val_df, num_classes)
            row = {
                "epoch": epoch,
                "train_loss": total / max(count, 1),
                "val_loss": val["loss"],
                "val_macro_f1": val["macro_f1"],
                "val_accuracy": val["accuracy"],
                "lr_backbone": optimizer.param_groups[0]["lr"],
                "epoch_seconds": time.perf_counter() - epoch_start,
            }
            history.append(row)
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            improved = val["macro_f1"] > best["macro_f1"] + 1e-9 or (
                abs(val["macro_f1"] - best["macro_f1"]) <= 1e-9 and val["loss"] < best["loss"]
            )
            if improved:
                best = {
                    "macro_f1": val["macro_f1"],
                    "loss": val["loss"],
                    "epoch": epoch,
                    "val": val,
                }
                torch.save(
                    {
                        "arch": arch,
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "config": config,
                        "seed": seed,
                        "epoch": epoch,
                        "class_folders": folders,
                        "num_features": model.num_features,
                        "mlflow_run_id": run.info.run_id,
                    },
                    CHECKPOINT_DIR / f"{stem}.pt",
                )
                np.savez_compressed(
                    CHECKPOINT_DIR / f"{stem}_val.npz",
                    logits=val_logits,
                    labels=val_df["label"].to_numpy(),
                    n_copies=val_df["n_copies"].to_numpy(),
                    cache_rows=val_df.index.to_numpy(),
                )
            print(
                f"[{stem}] epoch {epoch:3d} {'(frozen) ' if frozen else ''}"
                f"train_loss {row['train_loss']:.3f} val_loss {val['loss']:.3f} "
                f"val_f1 {val['macro_f1']:.3f} val_acc {val['accuracy']:.3f} "
                f"({row['epoch_seconds']:.0f} s)"
                f"{'  *' if improved else ''}",
                flush=True,
            )
            if epoch - best["epoch"] >= config["patience"]:
                print(f"[{stem}] early stop: no improvement for {config['patience']} epochs")
                break

        seconds = time.perf_counter() - start
        peak_gb = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
        recall = best["val"]["per_class"]["recall"]
        support = best["val"]["per_class"]["support_pictures"]
        final = {
            "best_epoch": best["epoch"],
            "best_val_macro_f1": best["macro_f1"],
            "best_val_accuracy": best["val"]["accuracy"],
            "best_val_loss": best["loss"],
            "train_seconds": seconds,
            "peak_gpu_memory_gb": peak_gb,
            **{
                f"val_recall_{f}": r
                for f, r, s in zip(folders, recall, support, strict=True)
                if s > 0
            },
        }
        mlflow.log_metrics(final)
        summary_path = CHECKPOINT_DIR / f"{stem}_summary.json"
        write_json(
            summary_path,
            {
                "arch": arch,
                "seed": seed,
                **final,
                "val": best["val"],
                "history": history,
                "class_folders": folders,
            },
        )
        mlflow.log_artifact(str(summary_path))
    print(
        f"[{stem}] best epoch {best['epoch']} val macro-F1 {best['macro_f1']:.3f} "
        f"({seconds / 60:.1f} min, peak GPU memory {peak_gb:.2f} GB)"
    )
    return final


def load_config(path: str | Path) -> dict:
    return read_yaml(Path(path))
