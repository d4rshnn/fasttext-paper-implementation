"""Create fixed IMDb optimization and final-holdout splits from canonical train."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/optimization"))
    parser.add_argument("--seed", type=int, default=202604)
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument("--validation-fraction", type=float, default=0.125,
                        help="fraction of the non-final-holdout pool")
    args = parser.parse_args()
    if not 0 < args.holdout_fraction < 1 or not 0 < args.validation_fraction < 1:
        parser.error("split fractions must be strictly between zero and one")

    source_train = read_jsonl(args.raw_dir / "train.jsonl")
    source_test = read_jsonl(args.raw_dir / "test.jsonl")
    test_texts = {row["text"] for row in source_test}
    clean, seen = [], set()
    excluded_test_duplicates = excluded_train_duplicates = 0
    for row in source_train:
        if row["text"] in test_texts:
            excluded_test_duplicates += 1
        elif row["text"] in seen:
            excluded_train_duplicates += 1
        else:
            seen.add(row["text"])
            clean.append(row)

    development, final_holdout = train_test_split(
        clean, test_size=args.holdout_fraction, random_state=args.seed,
        stratify=[row["label"] for row in clean],
    )
    train, validation = train_test_split(
        development, test_size=args.validation_fraction, random_state=args.seed + 1,
        stratify=[row["label"] for row in development],
    )
    splits = {"train": train, "validation": validation, "final_holdout": final_holdout}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        write_jsonl(args.output_dir / f"{name}.jsonl", list(rows))
        print(f"{name}: {len(rows)}; label counts={dict(sorted(Counter(r['label'] for r in rows).items()))}")
    manifest = {
        "source": "stanfordnlp/imdb canonical train split",
        "seed": args.seed,
        "holdout_fraction": args.holdout_fraction,
        "validation_fraction_of_development": args.validation_fraction,
        "excluded_test_duplicate_rows": excluded_test_duplicates,
        "excluded_duplicate_train_rows": excluded_train_duplicates,
        "split_counts": {name: len(rows) for name, rows in splits.items()},
        "protocol": "optimization runner may read train and validation only; final_holdout is reserved until selection is fixed",
        "historical_exposure": "some source reviews were included in earlier exploratory training/validation runs; this holdout is reserved from the new optimization series but is not pristine across the full project history",
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote split manifest to {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()

