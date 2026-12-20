"""The referral rule: refer if the top class is not normal, or if 'normal' is below the threshold."""

import pytest

from fetalscan.referral import NO_REFER_TEXT, REFER_TEXT, decide


@pytest.mark.parametrize("confidence", [0.05, 0.6, 0.99])
def test_abnormal_top_class_is_always_referred(confidence):
    r = decide("mild-ventriculomegaly", confidence, threshold=0.6)
    assert r.refer
    assert r.headline == REFER_TEXT


def test_confident_normal_is_not_referred():
    r = decide("normal", 0.95, threshold=0.6)
    assert not r.refer
    assert r.headline == NO_REFER_TEXT


def test_unsure_normal_is_referred():
    r = decide("normal", 0.59, threshold=0.6)
    assert r.refer
    assert "confidence" in r.reason.lower()


def test_exactly_at_threshold_is_not_referred():
    assert not decide("normal", 0.6, threshold=0.6).refer


def test_normal_class_name_is_configurable():
    assert not decide("Normal brain", 0.9, threshold=0.5, normal_class="Normal brain").refer
    assert decide("normal", 0.9, threshold=0.5, normal_class="Normal brain").refer


def test_to_dict_has_the_fields_the_api_returns():
    d = decide("normal", 0.3, threshold=0.6).to_dict()
    assert set(d) == {"refer", "headline", "reason", "threshold"}
    assert d["threshold"] == 0.6
