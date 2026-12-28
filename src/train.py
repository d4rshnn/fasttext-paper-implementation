"""Reproducible CPU/GPU SGD training functions; importing does not start training."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
import time

import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src.features import encode_features, generate_ngrams
from src.hierarchical_softmax import HierarchicalSoftmax
from src.model import AveragedEmbeddingClassifier
from src.preprocessing import tokenize
from src.utils import set_seed
from src.vocabulary import Vocabulary

LOGGER = logging.getLogger(__name__)


def linear_learning_rate(initial_rate: float, update_number: int, total_updates: int) -> float:
    """Linearly decay from the initial rate at update 1 to zero at the last update."""
    if initial_rate <= 0 or total_updates < 1 or update_number < 1:
        raise ValueError("learning rate and update counts must be positive")
    if update_number > total_updates:
        return 0.0
    if total_updates == 1:
        return initial_rate
    fraction = (update_number - 1) / (total_updates - 1)
    return initial_rate * max(0.0, 1.0 - fraction)


def _feature_lists(records, min_n, max_n, vocabulary, hash_size, hash_seed):
    result = []
    for row in records:
        result.append(encode_features(tokenize(row["text"]), min_n, max_n,
                                      vocabulary=vocabulary, hash_size=hash_size,
                                      hash_seed=hash_seed))
    return result


def _batches(features, labels, batch_size, order):
    from src.dataset import collate_feature_batch
    for start in range(0, len(order), batch_size):
        positions = order[start : start + batch_size]
        yield collate_feature_batch([(features[i], labels[i]) for i in positions])


def train_classifier(
    train_records: Sequence[dict],
    validation_records: Sequence[dict],
    config: dict,
    checkpoint_path: str | Path,
) -> dict:
    """Train a fastText classifier and save the best-validation portable checkpoint.

    Records contain `text` and `label`. The vocabulary (when enabled) is fit only
    on training text. Returns training/validation loss history, without touching test data.
    """
    if not train_records:
        raise ValueError("training records cannot be empty")
    if not validation_records:
        raise ValueError("validation records cannot be empty")
    run_started = time.perf_counter()
    seed = int(config.get("seed", 17))
    set_seed(seed)
    batch_size = int(config.get("batch_size", 128))
    epochs = int(config.get("epochs", 5))
    learning_rate = float(config.get("learning_rate", 0.1))
    if batch_size < 1 or epochs < 1 or learning_rate <= 0:
        raise ValueError("batch_size, epochs, and learning_rate must be positive")
    min_n = int(config.get("min_n", 1))
    max_n = int(config.get("max_n", 1))
    hash_size = config.get("hash_size")
    hash_seed = int(config.get("hash_seed", seed))
    labels = sorted({row["label"] for row in train_records}, key=lambda value: str(value))
    label_to_id = {label: index for index, label in enumerate(labels)}
    if len(labels) < 2:
        raise ValueError("training data must contain at least two classes")
    if any(row["label"] not in label_to_id for row in validation_records):
        raise ValueError("validation contains a label absent from training")

    vocabulary = None
    if hash_size is None:
        tokenized = [tokenize(row["text"]) for row in train_records]
        vocabulary = Vocabulary(int(config.get("min_feature_frequency", 1))).fit(
            [generate_ngrams(tokens, min_n, max_n) for tokens in tokenized]
        )
        feature_space_size = len(vocabulary)
    else:
        hash_size = int(hash_size)
        if hash_size < 1:
            raise ValueError("hash_size must be positive")
        feature_space_size = hash_size + 1
    train_features = _feature_lists(train_records, min_n, max_n, vocabulary, hash_size, hash_seed)
    validation_features = _feature_lists(validation_records, min_n, max_n, vocabulary, hash_size, hash_seed)
    train_labels = [label_to_id[row["label"]] for row in train_records]
    validation_labels = [label_to_id[row["label"]] for row in validation_records]

    device = torch.device(config.get("device", "cpu"))
    output_method = str(config.get("output_method", "softmax"))
    if output_method not in {"softmax", "hierarchical_softmax"}:
        raise ValueError("output_method must be 'softmax' or 'hierarchical_softmax'")
    embedding_dim = int(config.get("embedding_dim", 10))
    model = AveragedEmbeddingClassifier(
        feature_space_size, embedding_dim, len(labels)
    ).to(device)
    observed_frequencies = Counter(train_labels)
    class_frequencies = {index: observed_frequencies[index] for index in range(len(labels))}
    hierarchical_output = None
    if output_method == "hierarchical_softmax":
        hierarchical_output = HierarchicalSoftmax(embedding_dim, class_frequencies).to(device)
        parameters = [*model.parameters(), *hierarchical_output.parameters()]
    else:
        parameters = list(model.parameters())
    optimizer = torch.optim.SGD(parameters, lr=learning_rate)
    total_steps = epochs * ((len(train_records) + batch_size - 1) // batch_size)
    global_step = 0
    history = {"train_loss": [], "validation_loss": [], "validation_accuracy": [],
               "validation_precision_macro": [], "validation_recall_macro": [],
               "validation_f1_macro": []}
    best_accuracy = -1.0
    best_epoch = 0
    best_model_state = None
    best_hierarchical_state = None

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_records)).tolist()
        total_loss = 0.0
        seen = 0
        for feature_ids, batch_labels in _batches(train_features, train_labels, batch_size, order):
            global_step += 1
            lr = linear_learning_rate(learning_rate, global_step, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            feature_ids, batch_labels = feature_ids.to(device), batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            if hierarchical_output is None:
                loss = model.loss(model(feature_ids), batch_labels)
            else:
                representations = model.encode(feature_ids)
                loss = hierarchical_output.loss(representations, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch_labels)
            seen += len(batch_labels)

        model.eval()
        valid_loss = 0.0
        valid_predictions = []
        valid_truth = []
        with torch.no_grad():
            order = list(range(len(validation_records)))
            for feature_ids, batch_labels in _batches(validation_features, validation_labels, batch_size, order):
                feature_ids, batch_labels = feature_ids.to(device), batch_labels.to(device)
                if hierarchical_output is None:
                    logits = model(feature_ids)
                    batch_loss = model.loss(logits, batch_labels)
                    predictions = logits.argmax(dim=1)
                else:
                    probabilities = hierarchical_output.probabilities(model.encode(feature_ids))
                    batch_loss = hierarchical_output.loss(model.encode(feature_ids), batch_labels)
                    predictions = probabilities.argmax(dim=1)
                valid_loss += float(batch_loss) * len(batch_labels)
                valid_predictions.extend(predictions.cpu().tolist())
                valid_truth.extend(batch_labels.cpu().tolist())
        valid_accuracy = float(accuracy_score(valid_truth, valid_predictions))
        precision, recall, f1, _ = precision_recall_fscore_support(
            valid_truth, valid_predictions, labels=list(range(len(labels))),
            average="macro", zero_division=0)
        history["train_loss"].append(total_loss / seen)
        history["validation_loss"].append(valid_loss / len(validation_records))
        history["validation_accuracy"].append(valid_accuracy)
        history["validation_precision_macro"].append(float(precision))
        history["validation_recall_macro"].append(float(recall))
        history["validation_f1_macro"].append(float(f1))
        if valid_accuracy > best_accuracy:
            best_accuracy = valid_accuracy
            best_epoch = epoch + 1
            best_model_state = {key: value.detach().cpu().clone()
                                for key, value in model.state_dict().items()}
            if hierarchical_output is not None:
                best_hierarchical_state = {
                    key: value.detach().cpu().clone()
                    for key, value in hierarchical_output.state_dict().items()
                }
        LOGGER.info("epoch %d/%d train_loss=%.5f validation_loss=%.5f validation_accuracy=%.4f",
                    epoch + 1, epochs, history["train_loss"][-1],
                    history["validation_loss"][-1], history["validation_accuracy"][-1])

    history["best_epoch"] = best_epoch
    history["best_validation_accuracy"] = best_accuracy
    history["best_validation_precision_macro"] = history["validation_precision_macro"][best_epoch - 1]
    history["best_validation_recall_macro"] = history["validation_recall_macro"][best_epoch - 1]
    history["best_validation_f1_macro"] = history["validation_f1_macro"][best_epoch - 1]
    history["training_seconds"] = time.perf_counter() - run_started

    checkpoint = {
        "model_state": best_model_state,
        "output_method": output_method,
        "hierarchical_state": best_hierarchical_state,
        "class_frequencies": class_frequencies if hierarchical_output is not None else None,
        "model_config": {"feature_space_size": feature_space_size,
                         "embedding_dim": model.embedding_dim, "num_classes": len(labels)},
        "training_config": dict(config),
        "labels": labels,
        "vocabulary": vocabulary.to_dict() if vocabulary is not None else None,
        "history": history,
    }
    destination = Path(checkpoint_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, destination)
    return history

