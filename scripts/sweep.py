"""Train every architecture with several seeds, one run after another, logging each run.

``uv run python scripts/sweep.py`` trains configs/train/<arch>.yaml for seeds 0, 1 and 2. Each
run's output goes to logs/train_<arch>_s<seed>.log and a one-line status to logs/sweep.log. A run
that fails is retried once with half the batch size (in case of GPU memory), then skipped. Runs
that already finished (their models/checkpoints/<arch>_s<seed>_summary.json exists) are skipped,
so an interrupted sweep can simply be started again.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

from fetalscan.paths import CONFIGS_DIR, MODELS_DIR, REPO_ROOT

DEFAULT_ARCHS = [
    "baseline_cnn",
    "efficientnet_b0",
    "resnet50",
    "densenet121",
    "mobilenetv3_large",
    "convnext_tiny",
]


def log(line: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(REPO_ROOT / "logs" / "sweep.log", "a", encoding="utf-8") as f:
        f.write(f"{stamp} {line}\n")
    print(f"{stamp} {line}", flush=True)


def run(arch: str, seed: int, batch_size: int | None = None) -> bool:
    cmd = [
        sys.executable,
        "scripts/train.py",
        "--config",
        str(CONFIGS_DIR / "train" / f"{arch}.yaml"),
    ]
    cmd += ["--seed", str(seed)]
    env = {**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    if batch_size:
        env["FSC_BATCH_SIZE"] = str(batch_size)
    with open(REPO_ROOT / "logs" / f"train_{arch}_s{seed}.log", "w", encoding="utf-8") as out:
        return (
            subprocess.run(
                cmd, cwd=REPO_ROOT, stdout=out, stderr=subprocess.STDOUT, env=env
            ).returncode
            == 0
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archs", nargs="+", default=DEFAULT_ARCHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    (REPO_ROOT / "logs").mkdir(exist_ok=True)
    log(f"sweep start: {args.archs} x seeds {args.seeds}")
    for arch in args.archs:
        for seed in args.seeds:
            if (MODELS_DIR / "checkpoints" / f"{arch}_s{seed}_summary.json").exists():
                log(f"{arch} seed {seed}: already done, skipped")
                continue
            start = time.perf_counter()
            ok = run(arch, seed)
            if not ok:
                log(f"{arch} seed {seed} failed; retrying with batch size 16")
                ok = run(arch, seed, batch_size=16)
            minutes = (time.perf_counter() - start) / 60
            log(f"{arch} seed {seed}: {'done' if ok else 'FAILED'} in {minutes:.1f} min")
    log("sweep end")


if __name__ == "__main__":
    main()
