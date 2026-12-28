"""Bag-of-word and word n-gram feature construction."""

from __future__ import annotations

from collections.abc import Iterable


def generate_ngrams(tokens: Iterable[str], min_n: int = 1, max_n: int = 1) -> list[str]:
    """Return contiguous word n-grams, grouped by n and stable by position."""
    words = list(tokens)
    if min_n < 1 or max_n < min_n:
        raise ValueError("require 1 <= min_n <= max_n")
    return ["_".join(words[start : start + n])
            for n in range(min_n, max_n + 1)
            for start in range(0, len(words) - n + 1)]


def encode_features(
    tokens: Iterable[str],
    min_n: int,
    max_n: int,
    vocabulary=None,
    hash_size: int | None = None,
    hash_seed: int = 0,
) -> list[int]:
    """Generate n-grams and map them through a vocabulary or stable hash."""
    from src.hashing import feature_hash

    features = generate_ngrams(tokens, min_n, max_n)
    if vocabulary is not None and hash_size is not None:
        raise ValueError("choose vocabulary or hash_size, not both")
    if vocabulary is not None:
        return vocabulary.encode(features)
    if hash_size is not None:
        return [feature_hash(feature, hash_size, hash_seed) for feature in features]
    raise ValueError("vocabulary or hash_size is required")

