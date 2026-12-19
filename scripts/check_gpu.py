"""M0 environment check: CUDA PyTorch on the RTX 4050, and whether batch 32 at 224 px fits.

For each candidate backbone it runs a few AMP (fp16 + GradScaler) training steps on random
data and records peak GPU memory and training throughput. No pretrained weights are
downloaded. Output: reports/env_gpu_check.json

Usage:  uv run python scripts/check_gpu.py [--batch-size 32] [--models resnet50 ...]
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import fetalscan  # noqa: F401  (sets model-cache locations before timm is imported)
from fetalscan.paths import REPORTS_DIR

DEFAULT_MODELS = ["resnet50", "efficientnet_b0", "convnext_tiny", "mobilenetv3_large_100"]


def nvidia_driver_version() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def power_state() -> dict:
    """Battery vs AC power. Laptop GPUs are heavily throttled on battery, so speeds depend on it."""
    import psutil

    battery = psutil.sensors_battery()
    if battery is None:
        return {"power_plugged": None, "battery_percent": None}
    return {"power_plugged": battery.power_plugged, "battery_percent": round(battery.percent)}


def bench_model(name: str, batch_size: int, steps: int, warmup: int, channels_last: bool) -> dict:
    import timm
    import torch

    device = torch.device("cuda")
    model = timm.create_model(name, pretrained=False, num_classes=16).to(device).train()
    x = torch.randn(batch_size, 3, 224, 224, device=device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
        x = x.to(memory_format=torch.channels_last)
    y = torch.randint(0, 16, (batch_size,), device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = torch.nn.CrossEntropyLoss()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    def step() -> float:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        return float(loss.detach())

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    losses = [step() for _ in range(steps)]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    return {
        "model": name,
        "params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "batch_size": batch_size,
        "memory_format": "channels_last" if channels_last else "contiguous (NCHW)",
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 2),
        "train_images_per_second": round(batch_size * steps / elapsed, 1),
        "loss_finite": all(math.isfinite(v) for v in losses),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument(
        "--channels-last",
        action="store_true",
        help="Use channels_last tensors. Off by default: with cuDNN 9.24 on the RTX 4050, "
        "BatchNorm in channels_last is several times slower.",
    )
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "env_gpu_check.json")
    args = parser.parse_args()

    import timm
    import torch

    torch.backends.cudnn.benchmark = True
    report: dict = {
        "generated_by": "scripts/check_gpu.py",
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "timm": timm.__version__,
        "cuda_available": torch.cuda.is_available(),
        "nvidia_driver": nvidia_driver_version(),
        "power": power_state(),
        "note": "Throughput is only representative on AC power; memory use does not depend on it.",
    }
    if not torch.cuda.is_available():
        print(json.dumps(report, indent=2))
        raise SystemExit("CUDA is not available to PyTorch.")

    props = torch.cuda.get_device_properties(0)
    report["gpu"] = {
        "name": props.name,
        "total_memory_gb": round(props.total_memory / 1024**3, 2),
        "compute_capability": f"{props.major}.{props.minor}",
    }
    report["amp_fp16_training"] = []
    for name in args.models:
        try:
            res = bench_model(name, args.batch_size, args.steps, args.warmup, args.channels_last)
        except torch.OutOfMemoryError:
            res = {"model": name, "batch_size": args.batch_size, "error": "CUDA out of memory"}
        torch.cuda.empty_cache()
        print(res)
        report["amp_fp16_training"].append(res)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
