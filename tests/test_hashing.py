import pytest

from src.hashing import feature_hash
from src.features import encode_features


def test_hashing_is_stable_and_within_reserved_range():
    first = feature_hash("movie_good", 1000, seed=7)
    assert first == feature_hash("movie_good", 1000, seed=7)
    assert 1 <= first <= 1000
    assert first != feature_hash("movie_good", 1000, seed=8)


def test_collisions_share_bucket_and_repetitions_are_preserved():
    assert feature_hash("alpha", 1) == feature_hash("beta", 1) == 1
    ids = encode_features(["alpha", "beta", "alpha"], 1, 1, hash_size=1)
    assert ids == [1, 1, 1]


def test_invalid_hash_arguments_are_rejected():
    with pytest.raises(ValueError):
        feature_hash("word", 0)

