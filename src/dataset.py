"""JSONL dataset loading and variable-length feature batch padding."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.utils.data import Dataset

from src.utils import read_jsonl


class JsonlTextDataset(Dataset):
    """Small in-memory dataset for prepared `{text, label}` JSONL records."""

    def __init__(self, path: str) -> None:
        self.records = read_jsonl(path)
        if any(not isinstance(row.get("text"), str) or "label" not in row for row in self.records):
            raise ValueError("each JSONL row must contain string text and a label")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        return self.records[index]


def collate_feature_batch(rows: Sequence[tuple[Sequence[int], int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad feature lists with ID zero and return IDs and integer labels."""
    max_length = max((len(features) for features, _ in rows), default=0)
    ids = torch.zeros((len(rows), max_length), dtype=torch.long)
    labels = torch.tensor([label for _, label in rows], dtype=torch.long)
    for row_index, (features, _) in enumerate(rows):
        if features:
            ids[row_index, : len(features)] = torch.as_tensor(features, dtype=torch.long)
    return ids, labels

