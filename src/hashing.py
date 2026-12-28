"""Stable feature hashing using keyed BLAKE2b (independent of Python hash())."""

from __future__ import annotations

import hashlib


def feature_hash(feature: str, hash_size: int, seed: int = 0) -> int:
    """Map a string to [1, hash_size]; zero remains available for padding."""
    if hash_size < 1:
        raise ValueError("hash_size must be positive")
    if not isinstance(feature, str):
        raise TypeError("feature must be a string")
    key = int(seed).to_bytes(16, "little", signed=True)
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8, key=key).digest()
    return 1 + int.from_bytes(digest, "little") % hash_size

