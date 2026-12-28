"""Huffman-tree hierarchical softmax for large output vocabularies."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Hashable

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class HuffmanTree:
    """Binary Huffman tree paths; branch target 0 is left and 1 is right."""

    classes: tuple[Hashable, ...]
    paths: dict[Hashable, tuple[tuple[int, int], ...]]
    internal_nodes: int

    @classmethod
    def build(cls, frequencies: dict[Hashable, int]) -> "HuffmanTree":
        if not frequencies:
            raise ValueError("at least one class frequency is required")
        classes = tuple(sorted(frequencies, key=lambda value: str(value)))
        if any(int(frequencies[label]) < 1 for label in classes):
            raise ValueError("class frequencies must be positive")
        if len(classes) == 1:
            return cls(classes, {classes[0]: ()}, 0)

        # Heap tie-breaking by the smallest leaf index and insertion sequence
        # makes tree construction reproducible even when counts are equal.
        heap = []
        serial = 0
        for class_index, label in enumerate(classes):
            heapq.heappush(heap, (int(frequencies[label]), class_index, serial,
                                  ("leaf", label)))
            serial += 1
        nodes: dict[int, tuple] = {}
        next_node = 0
        while len(heap) > 1:
            left_freq, left_min, _, left = heapq.heappop(heap)
            right_freq, right_min, _, right = heapq.heappop(heap)
            node_id = next_node
            next_node += 1
            nodes[node_id] = (left, right)
            heapq.heappush(heap, (left_freq + right_freq, min(left_min, right_min),
                                  serial, ("node", node_id)))
            serial += 1

        paths = {}

        def visit(child, path):
            kind, value = child
            if kind == "leaf":
                paths[value] = tuple(path)
                return
            left, right = nodes[value]
            visit(left, [*path, (value, 0)])
            visit(right, [*path, (value, 1)])

        visit(heap[0][3], [])
        return cls(classes, paths, next_node)


class HierarchicalSoftmax(nn.Module):
    """One binary logistic decision per internal Huffman node."""

    def __init__(self, embedding_dim: int, class_frequencies: dict[Hashable, int]) -> None:
        super().__init__()
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive")
        self.tree = HuffmanTree.build(class_frequencies)
        self.embedding_dim = embedding_dim
        self.weights = nn.Parameter(torch.empty(self.tree.internal_nodes, embedding_dim))
        self.bias = nn.Parameter(torch.zeros(self.tree.internal_nodes))
        if self.tree.internal_nodes:
            nn.init.xavier_uniform_(self.weights)

    def node_logits(self, representations: torch.Tensor) -> torch.Tensor:
        return F.linear(representations, self.weights, self.bias)

    def probabilities(self, representations: torch.Tensor) -> torch.Tensor:
        """Return normalized probabilities in `tree.classes` order."""
        was_unbatched = representations.ndim == 1
        if was_unbatched:
            representations = representations.unsqueeze(0)
        logits = self.node_logits(representations)
        probs = []
        for label in self.tree.classes:
            probability = torch.ones(representations.shape[0], device=representations.device,
                                     dtype=representations.dtype)
            for node_id, branch in self.tree.paths[label]:
                decision = torch.sigmoid(logits[:, node_id])
                probability = probability * (decision if branch else (1.0 - decision))
            probs.append(probability)
        result = torch.stack(probs, dim=-1)
        return result.squeeze(0) if was_unbatched else result

    def loss(self, representations: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Mean path negative log-likelihood, computing only target path nodes."""
        if representations.ndim == 1:
            representations = representations.unsqueeze(0)
        labels = labels.long().reshape(-1)
        if len(labels) != len(representations):
            raise ValueError("labels and representations must have matching batch size")
        losses = []
        for row, class_index in enumerate(labels.tolist()):
            if class_index < 0 or class_index >= len(self.tree.classes):
                raise IndexError("class index is outside the Huffman tree")
            path = self.tree.paths[self.tree.classes[class_index]]
            if not path:
                losses.append(representations[row].sum() * 0.0 + self.weights.sum() * 0.0)
                continue
            node_ids = torch.tensor([node for node, _ in path], device=representations.device)
            targets = torch.tensor([branch for _, branch in path], device=representations.device,
                                   dtype=representations.dtype)
            path_logits = (self.weights[node_ids] * representations[row]).sum(dim=1) + self.bias[node_ids]
            losses.append(F.binary_cross_entropy_with_logits(path_logits, targets,
                                                              reduction="sum"))
        return torch.stack(losses).mean()

