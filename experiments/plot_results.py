"""Plot validation results from the completed optimization CSV."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path,
                        default=Path("experiments/results/optimization_runs.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("experiments/results/optimization_summary.png"))
    args = parser.parse_args()
    with args.results.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error("results CSV contains no completed experiments")
    numeric = ("embedding_dim", "learning_rate", "epochs", "hash_space_size",
               "validation_accuracy", "validation_f1", "training_seconds")
    for row in rows:
        for key in numeric:
            row[key] = float(row[key])

    features = sorted({row["feature_config"] for row in rows})
    reference_hash = {
        feature: Counter(int(row["hash_space_size"]) for row in rows
                         if row["feature_config"] == feature).most_common(1)[0][0]
        for feature in features
    }
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    specs = [
        ("embedding_dim", "Embedding dimension", axes[0, 0]),
        ("learning_rate", "Learning rate", axes[0, 1]),
        ("epochs", "Maximum epochs", axes[1, 0]),
        ("hash_space_size", "Hash-space size", axes[1, 1]),
    ]
    for key, title, axis in specs:
        plotted = False
        for feature in features:
            rows_feature = [row for row in rows if row["feature_config"] == feature]
            if key == "embedding_dim":
                subset = [r for r in rows_feature if r["learning_rate"] == 0.1 and r["epochs"] == 5
                          and r["hash_space_size"] == reference_hash[feature]]
            elif key == "learning_rate":
                subset = [r for r in rows_feature if r["embedding_dim"] == 10 and r["epochs"] == 5
                          and r["hash_space_size"] == reference_hash[feature]]
            elif key == "epochs":
                subset = [r for r in rows_feature if r["embedding_dim"] == 10 and r["learning_rate"] == 0.1
                          and r["hash_space_size"] == reference_hash[feature]]
            else:
                subset = [r for r in rows_feature if r["embedding_dim"] == 10 and r["learning_rate"] == 0.1
                          and r["epochs"] == 5]
            subset.sort(key=lambda row: row[key])
            if len({row[key] for row in subset}) > 1:
                axis.plot([r[key] for r in subset], [r["validation_accuracy"] for r in subset],
                          marker="o", label=feature)
                plotted = True
        axis.set_title(title)
        axis.set_xlabel(title)
        axis.set_ylabel("Best validation accuracy")
        axis.grid(True, alpha=0.25)
        if plotted:
            axis.legend()
        else:
            axis.text(0.5, 0.5, "Not varied in this sweep", ha="center", va="center",
                      transform=axis.transAxes, color="dimgray")
    dataset_label = "AG News" if "ag_news" in args.results.stem else "IMDb"
    fig.suptitle(f"{dataset_label} FastText validation sweeps")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    fig.savefig(args.output.with_suffix(".svg"))
    plt.close(fig)
    print(f"Saved plot to {args.output}")


if __name__ == "__main__":
    main()

