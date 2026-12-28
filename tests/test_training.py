import torch

from src.train import linear_learning_rate, train_classifier


def test_linear_learning_rate_reaches_zero_on_last_update():
    assert linear_learning_rate(0.5, 1, 3) == 0.5
    assert linear_learning_rate(0.5, 2, 3) == 0.25
    assert linear_learning_rate(0.5, 3, 3) == 0.0
    assert linear_learning_rate(0.5, 1, 1) == 0.5


def test_tiny_synthetic_training_writes_usable_checkpoint(tmp_path):
    train = [
        {"text": "bright good", "label": "positive"},
        {"text": "great excellent", "label": "positive"},
        {"text": "dark bad", "label": "negative"},
        {"text": "awful terrible", "label": "negative"},
    ]
    validation = [
        {"text": "good excellent", "label": "positive"},
        {"text": "bad awful", "label": "negative"},
    ]
    checkpoint_path = tmp_path / "tiny.pt"
    history = train_classifier(
        train,
        validation,
        {"epochs": 2, "batch_size": 2, "embedding_dim": 4,
         "learning_rate": 0.1, "seed": 3, "device": "cpu"},
        checkpoint_path,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert len(history["train_loss"]) == 2
    assert 1 <= history["best_epoch"] <= 2
    assert history["training_seconds"] > 0
    assert checkpoint["model_config"]["num_classes"] == 2
    assert checkpoint["vocabulary"] is not None
    assert all(torch.isfinite(torch.tensor(value)) for value in history["train_loss"])


def test_hashed_feature_training_supports_unseen_validation_features(tmp_path):
    train = [{"text": "red red", "label": 0}, {"text": "blue blue", "label": 1}]
    valid = [{"text": "unknown red", "label": 0}]
    history = train_classifier(train, valid, {
        "epochs": 1, "batch_size": 2, "embedding_dim": 3,
        "hash_size": 32, "seed": 1,
    }, tmp_path / "hashed.pt")
    assert len(history["validation_accuracy"]) == 1


def test_hierarchical_output_can_train_and_evaluate_synthetic_data(tmp_path):
    from src.evaluate import evaluate_checkpoint

    rows = [
        {"text": "warm kind", "label": 0},
        {"text": "nice bright", "label": 0},
        {"text": "cold cruel", "label": 1},
        {"text": "dark mean", "label": 1},
    ]
    path = tmp_path / "hierarchical.pt"
    history = train_classifier(rows, rows, {
        "epochs": 1, "batch_size": 2, "embedding_dim": 3,
        "seed": 5, "output_method": "hierarchical_softmax",
    }, path)
    result = evaluate_checkpoint(path, rows, batch_size=2)
    assert len(history["train_loss"]) == 1
    assert result["num_examples"] == 4
    assert result["accuracy"] >= 0.0

