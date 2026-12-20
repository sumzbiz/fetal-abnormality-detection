"""Draw the app's logo as a Windows icon for the desktop shortcut.

Redraws the mark in app/frontend/src/components/Logo.tsx (an ultrasound sector with the outline
of a fetal head inside it, on a navy tile) with Pillow, four times oversampled, and saves
packaging/windows/fetalscan.ico with the sizes Windows uses (16 to 256 pixels).

    uv run python scripts/make_icon.py
"""

from __future__ import annotations

import math

from PIL import Image, ImageDraw

from fetalscan.paths import REPO_ROOT

OUT = REPO_ROOT / "packaging" / "windows" / "fetalscan.ico"
SIZES = [16, 20, 24, 32, 40, 48, 64, 128, 256]
TILE = (0x0F, 0x23, 0x42, 255)
SECTOR = (0x17, 0x69, 0xC2)
WHITE = (255, 255, 255)


def draw_logo(px: int) -> Image.Image:
    """The 32-unit logo drawn at px x px pixels, oversampled 4x and reduced."""
    big = px * 4
    k = big / 32  # logo units to pixels

    def pt(x: float, y: float) -> tuple[float, float]:
        return x * k, y * k

    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle((0, 0, big - 1, big - 1), radius=8 * k, fill=TILE)

    # Sector: apex (16, 6) to (27, 23), arc of radius 14 through the bottom to (5, 23).
    cy = 23 - math.sqrt(14**2 - 11**2)
    a0, a1 = math.atan2(23 - cy, 27 - 16), math.atan2(23 - cy, 5 - 16)
    arc = [
        pt(16 + 14 * math.cos(a0 + (a1 - a0) * i / 64), cy + 14 * math.sin(a0 + (a1 - a0) * i / 64))
        for i in range(65)
    ]
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).polygon([pt(16, 6), *arc], fill=(*SECTOR, round(0.92 * 255)))
    img = Image.alpha_composite(img, layer)

    # Head outline: ellipse (16, 19), radii 6.2 x 5, stroke 2 centred on the path.
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.ellipse(
        (*pt(16 - 7.2, 19 - 6), *pt(16 + 7.2, 19 + 6)), outline=(*WHITE, 255), width=round(2 * k)
    )
    img = Image.alpha_composite(img, layer)

    # Midline: x = 16 from y 14.6 to 23.4, stroke 1.2, 70% opacity.
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    half = 0.6 * k
    ImageDraw.Draw(layer).rectangle(
        (16 * k - half, 14.6 * k, 16 * k + half, 23.4 * k), fill=(*WHITE, round(0.7 * 255))
    )
    img = Image.alpha_composite(img, layer)
    return img.resize((px, px), Image.Resampling.LANCZOS)


def main() -> None:
    frames = [draw_logo(s) for s in SIZES]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames[-1].save(OUT, format="ICO", sizes=[(s, s) for s in SIZES], append_images=frames[:-1])
    print(f"wrote {OUT.relative_to(REPO_ROOT)} ({OUT.stat().st_size / 1024:.0f} KB, sizes {SIZES})")


if __name__ == "__main__":
    main()
