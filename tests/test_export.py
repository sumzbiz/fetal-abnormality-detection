"""ONNX export: logits match PyTorch, and the exported features give the same CAM."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

from fetalscan import cam  # noqa: E402
from fetalscan.export import check_onnx_matches, export_onnx  # noqa: E402
from fetalscan.models import Classifier  # noqa: E402


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    model = Classifier("baseline_cnn", num_classes=3, pretrained=False).eval()
    path = tmp_path_factory.mktemp("onnx") / "classifier.onnx"
    export_onnx(model, path)
    return model, path


def test_outputs_and_dynamic_batch(exported):
    _, path = exported
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert [o.name for o in sess.get_outputs()] == ["logits", "features"]
    for batch in (1, 3):
        x = np.zeros((batch, 3, 224, 224), np.float32)
        logits, features = sess.run(None, {"input": x})
        assert logits.shape == (batch, 3)
        assert features.shape[0] == batch and features.ndim == 4


def test_logits_match_pytorch(exported):
    model, path = exported
    assert check_onnx_matches(model, path) < 1e-3


def test_cam_from_onnx_features_matches_pytorch(exported):
    model, path = exported
    x = np.random.default_rng(3).normal(size=(1, 3, 224, 224)).astype(np.float32)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    _, f_onnx = sess.run(None, {"input": x})
    with torch.no_grad():
        _, f_torch = model.forward_with_features(torch.from_numpy(x))
    w = model.fc.weight.detach().numpy()
    a = cam.scale_cam(cam.class_activation_map(f_onnx[0], w, 1), (224, 224))
    b = cam.scale_cam(cam.class_activation_map(f_torch[0].numpy(), w, 1), (224, 224))
    assert np.abs(a - b).max() < 1e-3
