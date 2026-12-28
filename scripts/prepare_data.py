"""Create reproducible train/validation/test JSONL splits without leakage."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--validation-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--limit-per-split", type=int, default=None,
                        help="optional reproducible stratified cap applied after splitting")
    args = parser.parse_args()
    if not 0 < args.validation_size < 1:
        parser.error("--validation-size must be between 0 and 1")
    if args.limit_per_split is not None and args.limit_per_split < 1:
        parser.error("--limit-per-split must be positive")

    source_train = read_jsonl(args.raw_dir / "train.jsonl")
    source_test = read_jsonl(args.raw_dir / "test.jsonl")
    if not source_train or not source_test:
        parser.error("raw train and test files must both contain examples")
    # Preserve the canonical test examples and keep their exact text out of the
    # fit partitions. Also deduplicate training text before splitting so a
    # repeated review cannot land on both sides of the validation boundary.
    test_texts = {row["text"] for row in source_test}
    filtered_train = []
    seen_train_texts = set()
    excluded_test_duplicates = 0
    excluded_train_duplicates = 0
    for row in source_train:
        if row["text"] in test_texts:
            excluded_test_duplicates += 1
        elif row["text"] in seen_train_texts:
            excluded_train_duplicates += 1
        else:
            filtered_train.append(row)
            seen_train_texts.add(row["text"])
    train, validation = train_test_split(
        filtered_train, test_size=args.validation_size, random_state=args.seed,
        stratify=[row["label"] for row in filtered_train],
    )
    if args.limit_per_split is not None:
        def cap(rows, split_seed):
            if len(rows) <= args.limit_per_split:
                return list(rows)
            selected, _ = train_test_split(
                rows, train_size=args.limit_per_split, random_state=split_seed,
                stratify=[row["label"] for row in rows],
            )
            return selected
        train = cap(train, args.seed + 1)
        validation = cap(validation, args.seed + 2)
        source_test = cap(source_test, args.seed + 3)

    splits = {"train": train, "validation": validation, "test": source_test}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        write_jsonl(args.output_dir / f"{name}.jsonl", list(rows))
        counts = Counter(row["label"] for row in rows)
        print(f"{name}: {len(rows)} examples; label counts={dict(sorted(counts.items()))}")
    print(f"Validation is a stratified subset of the canonical training partition (seed={args.seed}).")
    print(f"Excluded {excluded_test_duplicates} training rows matching test text and "
          f"{excluded_train_duplicates} duplicate training rows before splitting.")
    print("The canonical test partition remains held out from training and validation.")


if __name__ == "__main__":
    main()

