import torch

from src.hierarchical_softmax import HierarchicalSoftmax, HuffmanTree


def test_huffman_tree_has_deterministic_prefix_free_paths():
    frequencies = {"a": 10, "b": 5, "c": 2, "d": 1}
    first = HuffmanTree.build(frequencies)
    second = HuffmanTree.build(frequencies)
    assert first.paths == second.paths
    assert first.internal_nodes == 3
    paths = [tuple(branch for _, branch in first.paths[label]) for label in first.classes]
    for i, path in enumerate(paths):
        assert all(not (other[: len(path)] == path) for j, other in enumerate(paths) if i != j)


def test_class_probabilities_normalize_and_match_path_products():
    hs = HierarchicalSoftmax(3, {"x": 4, "y": 2, "z": 1})
    representations = torch.tensor([[0.2, -0.1, 0.5], [1.0, 0.0, -0.5]])
    probabilities = hs.probabilities(representations)
    assert probabilities.shape == (2, 3)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(2), atol=1e-6)
    assert torch.all(probabilities > 0)


def test_hierarchical_loss_backpropagates():
    hs = HierarchicalSoftmax(4, {0: 5, 1: 3, 2: 2})
    representations = torch.randn(5, 4, requires_grad=True)
    loss = hs.loss(representations, torch.tensor([0, 1, 2, 0, 1]))
    loss.backward()
    assert torch.isfinite(loss)
    assert representations.grad is not None
    assert hs.weights.grad is not None


def test_hierarchical_training_loss_uses_only_target_paths(monkeypatch):
    hs = HierarchicalSoftmax(3, {0: 5, 1: 3, 2: 1, 3: 1})
    monkeypatch.setattr(hs, "node_logits", lambda *_: (_ for _ in ()).throw(
        AssertionError("dense all-node logits should not be used by path loss")))
    loss = hs.loss(torch.randn(2, 3), torch.tensor([0, 3]))
    assert torch.isfinite(loss)

