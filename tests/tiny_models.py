"""Tiny hand-built ONNX models with the same inputs, outputs and metadata as the real release.

The classifier average-pools the input to a 3 x 7 x 7 "feature map" and applies a linear head,
so its CAM is exact and its logits follow from the head weights written to classifier.json.
The plane check ignores the image and always says brain (or always says other). The optional
plane-type model also ignores the image: its logits are fixed, so its probabilities are known.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CLASSES = [
    {"folder": "normal", "display_name": "Normal"},
    {"folder": "mild-ventriculomegaly", "display_name": "Mild ventriculomegaly"},
    {"folder": "arachnoid-cyst", "display_name": "Arachnoid cyst"},
]
PLANE_TYPES = [
    ("trans_thalamic", "Trans-thalamic"),
    ("trans_ventricular", "Trans-ventricular"),
    ("trans_cerebellar", "Trans-cerebellar"),
]
PLANE_TYPE_LOGITS = [0.0, 2.0, 0.5]
PLANE_TYPE_TEMPERATURE = 2.0


def _save(graph, path: Path) -> None:
    import onnx
    from onnx import helper

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _pooled_head(name: str, weight: np.ndarray, bias: np.ndarray, with_features: bool):
    from onnx import TensorProto, helper, numpy_helper

    k = weight.shape[0]
    outputs = [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["N", k])]
    if with_features:
        outputs.append(helper.make_tensor_value_info("features", TensorProto.FLOAT, ["N", 3, 7, 7]))
    nodes = [
        helper.make_node(
            "AveragePool", ["input"], ["features"], kernel_shape=[32, 32], strides=[32, 32]
        ),
        helper.make_node("GlobalAveragePool", ["features"], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "W", "b"], ["logits"], transB=1),
    ]
    return helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 3, 224, 224])],
        outputs,
        initializer=[numpy_helper.from_array(weight, "W"), numpy_helper.from_array(bias, "b")],
    )


def write_tiny_models(
    model_dir: Path,
    plane_says_brain: bool = True,
    referral_threshold: float = 0.6,
    seed: int = 0,
    plane_type: bool = False,
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    weight = rng.normal(size=(len(CLASSES), 3)).astype(np.float32)
    bias = np.zeros(len(CLASSES), np.float32)
    _save(_pooled_head("tiny_classifier", weight, bias, True), model_dir / "classifier.onnx")
    meta = {
        "model_version": "TEST-tiny-0",
        "arch": "tiny",
        "arch_display_name": "Tiny test model",
        "classes": CLASSES,
        "normal_class": "normal",
        "head": {"weight": weight.tolist(), "bias": bias.tolist()},
        "temperature": 1.0,
        "referral_threshold": referral_threshold,
    }
    (model_dir / "classifier.json").write_text(json.dumps(meta), encoding="utf-8")

    plane_bias = np.array([0.0, 9.0] if plane_says_brain else [9.0, 0.0], np.float32)
    _save(
        _pooled_head("tiny_plane", np.zeros((2, 3), np.float32), plane_bias, False),
        model_dir / "plane_check.onnx",
    )
    plane_meta = {"model_version": "TEST-plane-0", "threshold": 0.9, "classes": ["other", "brain"]}
    (model_dir / "plane_check.json").write_text(json.dumps(plane_meta), encoding="utf-8")
    if plane_type:
        _save(
            _pooled_head(
                "tiny_plane_type",
                np.zeros((len(PLANE_TYPES), 3), np.float32),
                np.array(PLANE_TYPE_LOGITS, np.float32),
                False,
            ),
            model_dir / "plane_type.onnx",
        )
        pt_meta = {
            "model_version": "TEST-planetype-0",
            "classes": [f for f, _ in PLANE_TYPES],
            "display_names": [d for _, d in PLANE_TYPES],
            "temperature": PLANE_TYPE_TEMPERATURE,
        }
        (model_dir / "plane_type.json").write_text(json.dumps(pt_meta), encoding="utf-8")
    return model_dir
