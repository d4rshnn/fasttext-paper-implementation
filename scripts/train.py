"""Run one configured IMDb training job; this command must be invoked manually."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.train import train_classifier
from src.utils import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    train_rows = read_jsonl(args.data_dir / "train.jsonl")
    validation_rows = read_jsonl(args.data_dir / "validation.jsonl")
    subset_size = config.get("dataset_subset_size")
    if subset_size is not None and int(subset_size) < len(train_rows):
        subset_size = int(subset_size)
        train_rows, _ = train_test_split(
            train_rows, train_size=subset_size, random_state=int(config.get("seed", 17)),
            stratify=[row["label"] for row in train_rows],
        )
    checkpoint = args.checkpoint or Path("checkpoints") / f"{config['experiment_name']}.pt"
    history = train_classifier(train_rows, validation_rows, config, checkpoint)
    print(json.dumps({"checkpoint": str(checkpoint), "history": history}, indent=2))


if __name__ == "__main__":
    main()

