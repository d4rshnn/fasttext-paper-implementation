"""Averaged-embedding low-rank linear text classifier from the paper."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class AveragedEmbeddingClassifier(nn.Module):
    """Embed sparse feature IDs, average them, then apply a linear classifier."""

    def __init__(self, feature_space_size: int, embedding_dim: int, num_classes: int) -> None:
        super().__init__()
        if feature_space_size < 1 or embedding_dim < 1 or num_classes < 2:
            raise ValueError("feature_space_size/embedding_dim must be positive and num_classes >= 2")
        self.feature_space_size = feature_space_size
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.embedding = nn.Embedding(feature_space_size, embedding_dim, padding_idx=0)
        self.classifier = nn.Linear(embedding_dim, num_classes)
        with torch.no_grad():
            self.embedding.weight[0].zero_()

    def encode(self, feature_ids: torch.Tensor, feature_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return the mean embedding per row; an empty row maps to a zero vector."""
        was_unbatched = feature_ids.ndim == 1
        if was_unbatched:
            feature_ids = feature_ids.unsqueeze(0)
        if feature_ids.ndim != 2:
            raise ValueError("feature_ids must have shape [batch, features] or [features]")
        if feature_mask is None:
            feature_mask = feature_ids.ne(0)
        else:
            if was_unbatched and feature_mask.ndim == 1:
                feature_mask = feature_mask.unsqueeze(0)
            if feature_mask.shape != feature_ids.shape:
                raise ValueError("feature_mask must match feature_ids shape")
            feature_mask = feature_mask.to(device=feature_ids.device, dtype=torch.bool)
        embedded = self.embedding(feature_ids)
        weights = feature_mask.unsqueeze(-1).to(embedded.dtype)
        summed = (embedded * weights).sum(dim=1)
        counts = weights.sum(dim=1).clamp_min(1.0)
        result = summed / counts
        return result.squeeze(0) if was_unbatched else result

    def forward(self, feature_ids: torch.Tensor, feature_mask: torch.Tensor | None = None) -> torch.Tensor:
        representation = self.encode(feature_ids, feature_mask)
        return self.classifier(representation)

    @staticmethod
    def probabilities(logits: torch.Tensor) -> torch.Tensor:
        return F.softmax(logits, dim=-1)

    @staticmethod
    def loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Negative log-likelihood for integer class labels."""
        return F.cross_entropy(logits, labels.long())

