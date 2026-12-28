import pytest

from src.vocabulary import Vocabulary


def test_vocab_fit_order_and_unknown():
    vocab = Vocabulary().fit([["z", "a"], ["z", "b"]])
    assert vocab.decode([0, 1, 2, 3, 4]) == ["<pad>", "<unk>", "z", "a", "b"]
    assert vocab.encode(["b", "missing"]) == [4, 1]


def test_min_frequency_and_round_trip():
    vocab = Vocabulary(min_frequency=2).fit([["keep", "drop"], ["keep"]])
    restored = Vocabulary.from_dict(vocab.to_dict())
    assert restored.decode(restored.encode(["keep", "drop"])) == ["keep", "<unk>"]


def test_bad_min_frequency_and_id_are_rejected():
    with pytest.raises(ValueError):
        Vocabulary(0)
    with pytest.raises(IndexError):
        Vocabulary().decode([2])

