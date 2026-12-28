import torch
import pytest

from src.model import AveragedEmbeddingClassifier


def test_embedding_lookup_and_averaging_ignore_padding():
    model = AveragedEmbeddingClassifier(8, 2, 3)
    with torch.no_grad():
        model.embedding.weight.copy_(torch.arange(16).reshape(8, 2).float())
        model.embedding.weight[0].zero_()
    result = model.encode(torch.tensor([[2, 4, 0]]))
    assert torch.equal(result, torch.tensor([[6.0, 7.0]]))


def test_forward_shape_and_probability_normalization():
    model = AveragedEmbeddingClassifier(12, 5, 4)
    logits = model(torch.tensor([[2, 3, 0], [4, 0, 0]]))
    probabilities = model.probabilities(logits)
    assert logits.shape == (2, 4)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(2))


def test_empty_rows_and_unbatched_inputs_are_supported():
    model = AveragedEmbeddingClassifier(5, 3, 2)
    batched = model.encode(torch.zeros((2, 0), dtype=torch.long))
    single = model(torch.tensor([0, 0]))
    assert torch.equal(batched, torch.zeros((2, 3)))
    assert single.shape == (2,)


def test_loss_and_backward_are_finite():
    model = AveragedEmbeddingClassifier(10, 4, 2)
    logits = model(torch.tensor([[2, 3], [4, 5]]))
    loss = model.loss(logits, torch.tensor([0, 1]))
    loss.backward()
    assert torch.isfinite(loss)
    assert model.embedding.weight.grad is not None
    assert model.classifier.weight.grad is not None


def test_invalid_dimensions_rejected():
    with pytest.raises(ValueError):
        AveragedEmbeddingClassifier(10, 4, 1)

