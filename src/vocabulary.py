"""Stable feature vocabulary with an explicit padding/unknown index."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable


class Vocabulary:
    """Map observed feature strings to indices; index zero is reserved."""

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"

    def __init__(self, min_frequency: int = 1) -> None:
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1")
        self.min_frequency = min_frequency
        self.token_to_id: dict[str, int] = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.id_to_token: list[str] = [self.PAD_TOKEN, self.UNK_TOKEN]
        self._fitted = False

    def fit(self, documents: Iterable[Iterable[str]]) -> "Vocabulary":
        counts: Counter[str] = Counter(token for doc in documents for token in doc)
        kept = sorted(
            (token for token, count in counts.items() if count >= self.min_frequency),
            key=lambda token: (-counts[token], token),
        )
        self.id_to_token = [self.PAD_TOKEN, self.UNK_TOKEN, *kept]
        self.token_to_id = {token: index for index, token in enumerate(self.id_to_token)}
        self._fitted = True
        return self

    def encode(self, tokens: Iterable[str]) -> list[int]:
        return [self.token_to_id.get(token, 1) for token in tokens]

    def decode(self, ids: Iterable[int]) -> list[str]:
        result = []
        for index in ids:
            if index < 0 or index >= len(self.id_to_token):
                raise IndexError(f"vocabulary index out of range: {index}")
            result.append(self.id_to_token[index])
        return result

    def __len__(self) -> int:
        return len(self.id_to_token)

    def to_dict(self) -> dict[str, object]:
        return {"min_frequency": self.min_frequency, "tokens": self.id_to_token}

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "Vocabulary":
        vocab = cls(min_frequency=int(payload["min_frequency"]))
        tokens = payload["tokens"]
        if not isinstance(tokens, list) or tokens[:2] != [cls.PAD_TOKEN, cls.UNK_TOKEN]:
            raise ValueError("invalid serialized vocabulary")
        if len(set(tokens)) != len(tokens):
            raise ValueError("serialized vocabulary contains duplicate entries")
        vocab.id_to_token = [str(token) for token in tokens]
        vocab.token_to_id = {token: index for index, token in enumerate(vocab.id_to_token)}
        vocab._fitted = True
        return vocab

