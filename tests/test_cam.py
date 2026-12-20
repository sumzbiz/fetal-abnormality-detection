"""The NumPy CAM equals Grad-CAM for a GAP -> linear head, and the display helpers behave."""

import numpy as np
import pytest

from fetalscan import cam


def test_cam_is_the_weighted_sum_of_feature_maps():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(5, 7, 7)).astype(np.float32)
    weights = rng.normal(size=(3, 5)).astype(np.float32)
    expected = sum(weights[2, k] * features[k] for k in range(5))
    assert np.allclose(cam.class_activation_map(features, weights, 2), expected, atol=1e-5)


def test_cam_mean_plus_bias_is_the_logit():
    rng = np.random.default_rng(1)
    features = rng.normal(size=(4, 7, 7)).astype(np.float32)
    weights = rng.normal(size=(2, 4)).astype(np.float32)
    bias = np.array([0.3, -0.2], np.float32)
    logits = weights @ features.mean(axis=(1, 2)) + bias
    for c in range(2):
        assert cam.class_activation_map(features, weights, c).mean() + bias[c] == pytest.approx(
            logits[c], abs=1e-5
        )


def test_scale_cam_range_and_size():
    m = cam.scale_cam(np.array([[-1.0, 0.0], [1.0, 3.0]], np.float32), (64, 48))
    assert m.shape == (48, 64)
    assert m.min() >= 0 and m.max() == pytest.approx(1.0, abs=1e-3)


def test_display_map_is_zero_outside_the_mask():
    raw = np.random.default_rng(2).normal(size=(7, 7)).astype(np.float32)
    mask = np.zeros((128, 128), bool)
    mask[20:110, 30:100] = True
    m, soft = cam.display_map(raw, 128, mask)
    rgba = cam.heatmap_rgba(m, soft)
    assert rgba.shape == (128, 128, 4)
    assert rgba[~mask][:, 3].max() == 0
    assert rgba[mask][:, 3].max() > 0


def test_energy_inside():
    m = np.zeros((10, 10), np.float32)
    m[:5] = 1.0
    mask = np.zeros((10, 10), bool)
    mask[:5] = True
    assert cam.energy_inside(m, mask) == pytest.approx(1.0)
    assert cam.energy_inside(m, ~mask) == pytest.approx(0.0)


def test_matches_pytorch_grad_cam():
    torch = pytest.importorskip("torch")
    pytest.importorskip("pytorch_grad_cam")
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    from fetalscan.models import Classifier

    torch.manual_seed(0)
    model = Classifier("baseline_cnn", num_classes=4, pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        _, features = model.forward_with_features(x)
    weights = model.fc.weight.detach().numpy()
    raw = [cam.class_activation_map(features[0].numpy(), weights, c) for c in range(4)]
    c = int(np.argmax([r.max() for r in raw]))  # a class with some positive evidence
    ours = cam.scale_cam(raw[c], (224, 224))

    with GradCAM(model=model, target_layers=[model.post_norm]) as grad_cam:
        theirs = grad_cam(input_tensor=x, targets=[ClassifierOutputTarget(c)])[0]
    assert theirs.shape == ours.shape
    assert np.abs(theirs - ours).max() < 1e-3
