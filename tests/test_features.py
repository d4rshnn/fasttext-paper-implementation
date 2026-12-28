from src.features import encode_features, generate_ngrams
from src.vocabulary import Vocabulary


def test_unigrams_and_bigrams_are_generated_consistently():
    assert generate_ngrams(["this", "movie", "is", "good"], 1, 2) == [
        "this", "movie", "is", "good", "this_movie", "movie_is", "is_good"
    ]


def test_vocab_encoding_uses_same_feature_order():
    vocab = Vocabulary().fit([["red", "blue", "red_blue"]])
    assert encode_features(["red", "blue"], 1, 2, vocabulary=vocab) == [3, 2, 4]


def test_invalid_ngram_range_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        generate_ngrams(["word"], 2, 1)

