"""Run a validation-only, one-factor-at-a-time IMDb hyperparameter sweep."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train import train_classifier
from src.utils import read_jsonl


FIELDS = [
    "experiment_id", "feature_config", "embedding_dim", "learning_rate", "epochs",
    "batch_size", "hash_space_size", "seed", "training_seconds",
    "validation_accuracy", "validation_precision", "validation_recall", "validation_f1",
    "best_validation_epoch", "checkpoint", "configuration_json",
]


def build_grid(grid: dict) -> list[dict]:
    """Build a deduplicated reference-centered one-factor-at-a-time grid."""
    output = {}
    for features in grid["feature_configs"]:
        name = features["name"]
        base_hash = int(features["reference_hash_size"])
        settings = []
        # Embedding dimension sweep, with the paper's 10-dimensional anchor.
        settings.extend((dim, 0.1, 5, base_hash) for dim in grid["embedding_dims"])
        # Learning-rate sweep at the paper's 10 dimensions and 5 epochs.
        settings.extend((10, rate, 5, base_hash) for rate in grid["learning_rates"])
        # Epoch sweep at the same reference configuration.
        settings.extend((10, 0.1, epoch, base_hash) for epoch in grid["epoch_options"])
        # Hash-size sweep, keeping every other setting fixed.
        settings.extend((10, 0.1, 5, size) for size in features["hash_sizes"])
        for dim, rate, epochs, hash_size in settings:
            config = {
                "experiment_name": name,
                "output_method": grid.get("output_method", "softmax"),
                "embedding_dim": int(dim),
                "learning_rate": float(rate),
                "epochs": int(epochs),
                "batch_size": int(grid.get("batch_size", 128)),
                "min_n": int(features["min_n"]),
                "max_n": int(features["max_n"]),
                "hash_size": int(hash_size),
                "hash_seed": int(grid["seed"]),
                "seed": int(grid["seed"]),
                "device": grid.get("device", "cpu"),
            }
            key = (name, dim, rate, epochs, hash_size)
            output[key] = config
    for item in grid.get("explicit_configs", []):
        config = {
            "experiment_name": item["feature_config"],
            "output_method": grid.get("output_method", "softmax"),
            "embedding_dim": int(item["embedding_dim"]),
            "learning_rate": float(item["learning_rate"]),
            "epochs": int(item["epochs"]),
            "batch_size": int(grid.get("batch_size", 128)),
            "min_n": 1,
            "max_n": 1 if item["feature_config"] == "unigram" else 2,
            "hash_size": int(item["hash_size"]),
            "hash_seed": int(grid["seed"]),
            "seed": int(grid["seed"]),
            "device": grid.get("device", "cpu"),
        }
        key = (item["feature_config"], config["embedding_dim"], config["learning_rate"],
               config["epochs"], config["hash_size"])
        output[key] = config
    return list(output.values())


def experiment_id(config: dict, prefix: str) -> str:
    rate = f"{config['learning_rate']:.3f}".rstrip("0").rstrip(".").replace(".", "p")
    return (f"{prefix}_{config['experiment_name']}_d{config['embedding_dim']}_"
            f"lr{rate}_e{config['epochs']}_h{config['hash_size']}_s{config['seed']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, default=ROOT / "configs" / "optimization_grid.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/optimization")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints/optimization")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/results/optimization_runs.csv")
    args = parser.parse_args()
    grid = json.loads(args.grid.read_text(encoding="utf-8"))
    train_records = read_jsonl(args.data_dir / "train.jsonl")
    validation_records = read_jsonl(args.data_dir / "validation.jsonl")
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if args.output.exists():
        with args.output.open(newline="", encoding="utf-8") as stream:
            completed = {row["experiment_id"] for row in csv.DictReader(stream)}
    new_file = not args.output.exists() or args.output.stat().st_size == 0
    with args.output.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        configs = build_grid(grid)
        for index, config in enumerate(configs, start=1):
            run_id = experiment_id(config, grid.get("experiment_prefix", "experiment"))
            if run_id in completed:
                print(f"skip {run_id}: already recorded")
                continue
            config["experiment_name"] = run_id
            checkpoint = args.checkpoint_dir / f"{run_id}.pt"
            print(f"[{index}/{len(configs)}] running {run_id}", flush=True)
            history = train_classifier(train_records, validation_records, config, checkpoint)
            row = {
                "experiment_id": run_id,
                "feature_config": run_id.split("_d", 1)[0].removeprefix(
                    grid.get("experiment_prefix", "experiment") + "_"),
                "embedding_dim": config["embedding_dim"],
                "learning_rate": config["learning_rate"],
                "epochs": config["epochs"],
                "batch_size": config["batch_size"],
                "hash_space_size": config["hash_size"],
                "seed": config["seed"],
                "training_seconds": history["training_seconds"],
                "validation_accuracy": history["best_validation_accuracy"],
                "validation_precision": history["best_validation_precision_macro"],
                "validation_recall": history["best_validation_recall_macro"],
                "validation_f1": history["best_validation_f1_macro"],
                "best_validation_epoch": history["best_epoch"],
                "checkpoint": str(checkpoint),
                "configuration_json": json.dumps(config, sort_keys=True),
            }
            writer.writerow(row)
            stream.flush()
            completed.add(run_id)
            print(f"  best val accuracy={row['validation_accuracy']:.4f}, "
                  f"epoch={row['best_validation_epoch']}, "
                  f"seconds={row['training_seconds']:.2f}", flush=True)
    print(f"Saved {len(completed)} experiment rows to {args.output}")


if __name__ == "__main__":
    main()

