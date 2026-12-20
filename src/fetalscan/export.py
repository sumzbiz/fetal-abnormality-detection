"""ONNX export of the classifier (logits + features) and the plane check, with metadata (torch)."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import numpy as np
import torch

from fetalscan import preprocess as pp
from fetalscan.datasets_cache import cache_fingerprint
from fetalscan.io_utils import write_json
from fetalscan.models import DISPLAY_NAMES, Classifier, ExportWrapper

OPSET = 18


def load_checkpoint(path: str | Path, num_classes: int | None = None) -> tuple[Classifier, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    n = num_classes or len(ckpt["class_folders"])
    model = Classifier(ckpt["arch"], n, ckpt["config"]["dropout"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_onnx(model: Classifier, path: Path, with_features: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    module = ExportWrapper(model) if with_features else model
    dummy = torch.zeros(1, 3, pp.OUTPUT_SIZE, pp.OUTPUT_SIZE)
    outputs = ["logits", "features"] if with_features else ["logits"]
    torch.onnx.export(
        module.eval(),
        (dummy,),
        str(path),
        input_names=["input"],
        output_names=outputs,
        dynamic_axes={name: {0: "batch"} for name in ["input", *outputs]},
        opset_version=OPSET,
        dynamo=False,
    )


def check_onnx_matches(model: Classifier, path: Path, atol: float = 1e-4) -> float:
    """Largest absolute logit difference between PyTorch and ONNX Runtime on random input."""
    import onnxruntime as ort

    x = (
        np.random.default_rng(0)
        .normal(size=(2, 3, pp.OUTPUT_SIZE, pp.OUTPUT_SIZE))
        .astype(np.float32)
    )
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(["logits"], {"input": x})[0]
    diff = float(np.abs(ref - got).max())
    if diff > atol * max(1.0, float(np.abs(ref).max())):
        raise AssertionError(f"ONNX logits differ from PyTorch by {diff:g}")
    return diff


def classifier_metadata(
    model: Classifier,
    ckpt: dict,
    onnx_path: Path,
    class_folders: list[str],
    display_names: list[str],
    temperature: float = 1.0,
    referral_threshold: float = 0.5,
    extra: dict | None = None,
) -> dict:
    digest = sha256(onnx_path)
    return {
        "model_version": f"{ckpt['arch']}-s{ckpt['seed']}-{date.today():%Y%m%d}-{digest[:8]}",
        "arch": ckpt["arch"],
        "arch_display_name": DISPLAY_NAMES[ckpt["arch"]],
        "seed": ckpt["seed"],
        "best_epoch": ckpt["epoch"],
        "input": {
            "name": "input",
            "size": pp.OUTPUT_SIZE,
            "mean": pp.IMAGENET_MEAN.tolist(),
            "std": pp.IMAGENET_STD.tolist(),
        },
        "outputs": ["logits", "features"],
        "classes": [
            {"folder": f, "display_name": d}
            for f, d in zip(class_folders, display_names, strict=True)
        ],
        "normal_class": "normal",
        "head": {
            "weight": model.fc.weight.detach().numpy().astype(float).round(7).tolist(),
            "bias": model.fc.bias.detach().numpy().astype(float).round(7).tolist(),
        },
        "temperature": temperature,
        "referral_threshold": referral_threshold,
        "preprocess_version": pp.PREPROCESS_VERSION,
        "preprocess_fingerprint": cache_fingerprint(),
        "onnx_file": onnx_path.name,
        "onnx_sha256": digest,
        **(extra or {}),
    }


def write_metadata(path: Path, meta: dict) -> None:
    write_json(path, meta)
