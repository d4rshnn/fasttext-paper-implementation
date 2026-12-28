"""Evaluate a manually trained checkpoint on a prepared data split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import evaluate_checkpoint, save_results
from src.utils import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--split", choices=("validation", "test", "final_holdout"), default="test")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = evaluate_checkpoint(args.checkpoint,
        read_jsonl(args.data_dir / f"{args.split}.jsonl"), args.batch_size, args.device)
    result["split"] = args.split
    output = args.output or Path("experiments/results") / f"{args.checkpoint.stem}_{args.split}.json"
    save_results(result, output)
    print(f"Saved evaluation to {output}")


if __name__ == "__main__":
    main()

