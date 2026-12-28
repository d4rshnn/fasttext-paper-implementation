import json

from src.evaluate import evaluate_checkpoint, save_results
from src.train import train_classifier


def test_evaluation_metrics_and_json_serialization(tmp_path):
    train = [
        {"text": "good bright", "label": "pos"},
        {"text": "great nice", "label": "pos"},
        {"text": "bad dark", "label": "neg"},
        {"text": "awful mean", "label": "neg"},
    ]
    checkpoint = tmp_path / "synthetic.pt"
    train_classifier(train, train, {"epochs": 1, "batch_size": 2,
                     "embedding_dim": 3, "seed": 9}, checkpoint)
    result = evaluate_checkpoint(checkpoint, train, batch_size=2)
    assert result["num_examples"] == 4
    assert len(result["confusion_matrix"]) == 2
    assert 0.0 <= result["accuracy"] <= 1.0
    assert result["inference_seconds"] >= 0.0
    assert result["training_seconds"] > 0.0
    assert result["best_validation_epoch"] == 1
    output = tmp_path / "results.json"
    save_results(result, output)
    assert json.loads(output.read_text())["num_examples"] == 4

