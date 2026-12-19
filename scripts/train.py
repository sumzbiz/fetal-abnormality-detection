"""Train one classifier: ``uv run python scripts/train.py --config configs/train/resnet50.yaml --seed 0``.

See fetalscan.train for what is trained and logged. Checkpoints go to models/checkpoints/ and runs
to MLflow (sqlite:///mlflow.db; view with ``uv run mlflow ui --backend-store-uri sqlite:///mlflow.db``).
"""

from __future__ import annotations

import argparse
import os

from fetalscan.train import load_config, train_one


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, help="override the config (for quick checks)")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if os.environ.get("FSC_BATCH_SIZE"):  # set by scripts/sweep.py when retrying after a failure
        config["batch_size"] = int(os.environ["FSC_BATCH_SIZE"])
    train_one(config, args.seed)


if __name__ == "__main__":
    main()
