"""Time the whole analysis on this computer (used by benchmark.bat in the Windows package).

Runs the shipped pipeline (decode, preprocess, plane check, classify, heatmap) on the sample
images, with 2 and 4 CPU threads, and prints the median and 95th-percentile time per scan.
The result is also written to logs/benchmark.txt.
"""

from __future__ import annotations

import os
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

from app.backend.settings import Settings


def _images(samples_dir: Path) -> list[bytes]:
    files = sorted(p for p in samples_dir.glob("test-scan-*") if p.is_file())
    if files:
        return [p.read_bytes() for p in files]
    # No samples: a synthetic grey scan still exercises decode and preprocessing.
    import io

    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(0)
    img = np.clip(rng.rayleigh(30, (560, 800)), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return [buf.getvalue()]


def main() -> int:
    from fetalscan.inference import Pipeline

    settings = Settings()
    images = _images(settings.samples_dir)
    lines = [
        f"FetalScan Check speed test, {datetime.now():%d %b %Y %H:%M}",
        f"Computer: {platform.platform()}, {platform.processor() or 'unknown CPU'}, "
        f"{os.cpu_count()} logical CPUs",
        f"Images: {len(images)} (each analysed 5 times after one warm-up)",
    ]
    for threads in (2, 4):
        pipe = Pipeline(settings.model_dir, threads=threads)
        pipe.analyse(images[0])  # warm-up
        times = []
        for _ in range(5):
            for data in images:
                start = time.perf_counter()
                pipe.analyse(data)
                times.append(time.perf_counter() - start)
        times.sort()
        p95 = times[min(len(times) - 1, round(0.95 * (len(times) - 1)))]
        lines.append(
            f"{threads} threads: median {statistics.median(times):.2f} s, "
            f"95th percentile {p95:.2f} s per scan"
        )
    lines.append("Target: under 2 seconds per scan.")
    text = "\n".join(lines)
    print(text)
    logs = Path(__file__).resolve().parents[2] / "logs"
    logs.mkdir(exist_ok=True)
    (logs / "benchmark.txt").write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
