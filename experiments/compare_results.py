"""Compare already-generated unigram and unigram+bigram JSON result files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="*", type=Path,
                        default=[Path("experiments/results/unigram_test.json"),
                                 Path("experiments/results/unigram_bigram_test.json")])
    args = parser.parse_args()
    rows = []
    for path in args.results:
        if not path.exists():
            parser.error(f"result file not found: {path}")
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    columns = ("experiment_name", "accuracy", "precision_macro", "recall_macro",
               "f1_macro", "inference_seconds", "examples_per_second")
    print("\t".join(columns))
    for row in rows:
        print("\t".join(str(row.get(column, "")) for column in columns))


if __name__ == "__main__":
    main()

