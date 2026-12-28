"""Metrics and inference evaluation for saved classifier checkpoints."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.features import encode_features
from src.hierarchical_softmax import HierarchicalSoftmax
from src.model import AveragedEmbeddingClassifier
from src.preprocessing import tokenize
from src.vocabulary import Vocabulary


def load_checkpoint(path: str | Path, device: str = "cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = AveragedEmbeddingClassifier(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    hierarchical_output = None
    if checkpoint.get("output_method", "softmax") == "hierarchical_softmax":
        hierarchical_output = HierarchicalSoftmax(
            checkpoint["model_config"]["embedding_dim"], checkpoint["class_frequencies"]
        ).to(device)
        hierarchical_output.load_state_dict(checkpoint["hierarchical_state"])
        hierarchical_output.eval()
    vocabulary = (Vocabulary.from_dict(checkpoint["vocabulary"])
                  if checkpoint.get("vocabulary") is not None else None)
    return checkpoint, model, vocabulary, hierarchical_output


def evaluate_checkpoint(checkpoint_path: str | Path, records: list[dict],
                        batch_size: int = 256, device: str = "cpu") -> dict:
    """Evaluate records and time model inference only (featureization excluded)."""
    if not records:
        raise ValueError("evaluation records cannot be empty")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    checkpoint, model, vocabulary, hierarchical_output = load_checkpoint(checkpoint_path, device)
    training_config = checkpoint["training_config"]
    min_n, max_n = int(training_config.get("min_n", 1)), int(training_config.get("max_n", 1))
    hash_size = training_config.get("hash_size")
    hash_seed = int(training_config.get("hash_seed", training_config.get("seed", 17)))
    labels = checkpoint["labels"]
    label_to_id = {label: index for index, label in enumerate(labels)}
    if any(row["label"] not in label_to_id for row in records):
        raise ValueError("evaluation data contains labels absent from checkpoint")
    feature_rows = [encode_features(tokenize(row["text"]), min_n, max_n,
                                    vocabulary=vocabulary,
                                    hash_size=int(hash_size) if hash_size is not None else None,
                                    hash_seed=hash_seed) for row in records]
    true_ids = [label_to_id[row["label"]] for row in records]
    predictions = []
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            rows = feature_rows[start : start + batch_size]
            max_length = max(map(len, rows), default=0)
            ids = torch.zeros((len(rows), max_length), dtype=torch.long, device=device)
            for row_index, features in enumerate(rows):
                if features:
                    ids[row_index, :len(features)] = torch.tensor(features, dtype=torch.long, device=device)
            if hierarchical_output is None:
                batch_predictions = model(ids).argmax(dim=1)
            else:
                batch_predictions = hierarchical_output.probabilities(model.encode(ids)).argmax(dim=1)
            predictions.extend(batch_predictions.cpu().tolist())
    inference_seconds = time.perf_counter() - started
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_ids, predictions, labels=list(range(len(labels))), average="macro", zero_division=0
    )
    return {
        "experiment_name": training_config.get("experiment_name", Path(checkpoint_path).stem),
        "checkpoint": str(checkpoint_path),
        "num_examples": len(records),
        "accuracy": float(accuracy_score(true_ids, predictions)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "confusion_matrix": confusion_matrix(true_ids, predictions,
                                               labels=list(range(len(labels)))).tolist(),
        "class_labels": labels,
        "training_seconds": checkpoint.get("history", {}).get("training_seconds"),
        "best_validation_epoch": checkpoint.get("history", {}).get("best_epoch"),
        "best_validation_accuracy": checkpoint.get("history", {}).get("best_validation_accuracy"),
        "training_config": training_config,
        "inference_seconds": inference_seconds,
        "examples_per_second": len(records) / inference_seconds if inference_seconds > 0 else None,
        "timing_scope": "model forward pass only; tokenization and feature construction excluded",
    }


def save_results(result: dict, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix.lower() == ".csv":
        row = {key: (json.dumps(value) if isinstance(value, (list, dict)) else value)
               for key, value in result.items()}
        with destination.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
    else:
        destination.write_text(json.dumps(result, indent=2), encoding="utf-8")

