"""The demo script and the desktop icon, made for running the app on Preethi's laptop."""

from fetalscan.io_utils import read_json
from fetalscan.paths import REPO_ROOT
from scripts.make_demo_script import content, to_markdown
from scripts.make_icon import SIZES, draw_logo


def test_demo_script_quotes_the_measured_numbers():
    c = content()
    text = to_markdown(c)
    t = read_json(REPO_ROOT / "reports" / "test_metrics.json")
    threshold = read_json(REPO_ROOT / "reports" / "referral_threshold.json")["chosen"]["threshold"]
    assert f"below {100 * threshold:.0f}%" in text
    assert f"{t['test_pictures']} distinct pictures from {t['test_cases']} cases" in text
    assert f"right {100 * t['accuracy']:.0f}% of the time" in text
    assert len(c["steps"]) == 10
    assert all(click and say for click, say in c["steps"])
    # what Preethi says during the demo never calls the suggestion a diagnosis
    assert "diagnos" not in " ".join(say for _, say in c["steps"]).lower()


def test_icon_is_the_logo_on_a_rounded_tile():
    img = draw_logo(64)
    assert img.size == (64, 64)
    assert img.mode == "RGBA"
    assert img.getpixel((0, 0))[3] == 0  # rounded corner: transparent
    r, _, b, a = img.getpixel((32, 4))  # above the sector's apex: the navy tile
    assert a == 255
    assert b > r
    assert SIZES[0] == 16
    assert SIZES[-1] == 256
