"""The referral rule (no torch).

Refer to a fetal medicine specialist when the model's top class is not "normal", or when it is
"normal" but the calibrated confidence is below the threshold chosen on the validation split
(scripts/choose_threshold.py). A confidence exactly at the threshold is not referred.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

REFER_TEXT = "Refer to fetal medicine specialist"
NO_REFER_TEXT = "No referral suggested by the model"


@dataclass(frozen=True)
class Referral:
    refer: bool
    headline: str
    reason: str
    threshold: float

    def to_dict(self) -> dict:
        return asdict(self)


def decide(
    top_class: str, confidence: float, threshold: float, normal_class: str = "normal"
) -> Referral:
    if top_class != normal_class:
        return Referral(
            True, REFER_TEXT, "The model's top suggestion is an abnormality.", threshold
        )
    if confidence < threshold:
        return Referral(
            True,
            REFER_TEXT,
            f"The model suggests normal, but its confidence ({confidence:.0%}) is below the "
            f"referral threshold ({threshold:.0%}).",
            threshold,
        )
    return Referral(
        False,
        NO_REFER_TEXT,
        f"The model suggests normal with confidence {confidence:.0%} (threshold {threshold:.0%}). "
        "The clinician decides.",
        threshold,
    )
