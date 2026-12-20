"""CPU latency of each candidate architecture through ONNX Runtime.

Latency does not depend on the weights, so each architecture is exported from its seed-0
checkpoint (or with random weights if there is none) to a throwaway file under .cache/latency/.
One 224x224 image is timed at 2 and 4 threads (median and 95th percentile of 50 runs after 10
warm-up runs), with the process limited to 4 logical CPUs. This laptop's CPU (Ryzen 7 7840HS) is
much faster than a typical low-spec laptop, so the shipped benchmark.bat measures the real target.

Writes reports/latency_candidates.json.
"""

from __future__ import annotations

import argparse
import platform
import time

import numpy as np
import psutil
import torch

from fetalscan.export import export_onnx, load_checkpoint
from fetalscan.io_utils import write_json
from fetalscan.models import ARCHITECTURES, Classifier
from fetalscan.paths import CACHE_DIR, MODELS_DIR, REPORTS_DIR


def time_session(path, threads: int, runs: int = 50, warmup: int = 10) -> dict:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).normal(size=(1, 3, 224, 224)).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"input": x})
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        sess.run(None, {"input": x})
        times.append((time.perf_counter() - start) * 1000)
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archs", nargs="+", default=list(ARCHITECTURES))
    args = parser.parse_args()
    proc = psutil.Process()
    proc.cpu_affinity(list(range(min(4, psutil.cpu_count()))))
    out_dir = CACHE_DIR / "latency"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for arch in args.archs:
        ckpt = MODELS_DIR / "checkpoints" / f"{arch}_s0.pt"
        if ckpt.exists():
            model, _ = load_checkpoint(ckpt)
        else:
            model = Classifier(arch, 16, pretrained=False).eval()
        path = out_dir / f"{arch}.onnx"
        with torch.no_grad():
            export_onnx(model, path)
        params = sum(p.numel() for p in model.parameters())
        results[arch] = {
            "parameters_millions": round(params / 1e6, 2),
            "onnx_mb": round(path.stat().st_size / 2**20, 1),
            "threads_2": time_session(path, 2),
            "threads_4": time_session(path, 4),
        }
        r = results[arch]
        print(
            f"{arch:20s} {r['parameters_millions']:6.2f} M params  2 threads "
            f"{r['threads_2']['median_ms']:7.1f} ms  4 threads {r['threads_4']['median_ms']:7.1f} ms"
        )
    write_json(
        REPORTS_DIR / "latency_candidates.json",
        {
            "produced_by": "scripts/benchmark_latency.py",
            "what": "classifier forward pass only, one 224x224 image, ONNX Runtime CPU",
            "cpu": platform.processor() or "unknown",
            "affinity_cpus": len(proc.cpu_affinity()),
            "architectures": results,
        },
    )


if __name__ == "__main__":
    main()
