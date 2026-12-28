"""Manually run both configured IMDb experiments (training is never auto-started)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    for name in ("unigram", "unigram_bigram"):
        config = ROOT / "configs" / f"{name}.json"
        checkpoint = ROOT / "checkpoints" / f"{name}.pt"
        subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"),
                        "--config", str(config), "--checkpoint", str(checkpoint)],
                       cwd=ROOT, check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"),
                        "--checkpoint", str(checkpoint), "--split", "test",
                        "--output", str(ROOT / "experiments" / "results" / f"{name}_test.json")],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    main()

