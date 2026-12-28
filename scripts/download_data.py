"""Download the canonical train/test partitions of stanfordnlp/imdb as JSONL."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    dataset = load_dataset("stanfordnlp/imdb")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        rows = [{"text": row["text"], "label": int(row["label"])} for row in dataset[split]]
        write_jsonl(args.output_dir / f"{split}.jsonl", rows)
        counts = Counter(row["label"] for row in rows)
        print(f"{split}: {len(rows)} examples; label counts={dict(sorted(counts.items()))}")
    print(f"Saved source partitions under {args.output_dir}; no model was trained.")


if __name__ == "__main__":
    main()

