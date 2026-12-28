from src.preprocessing import normalize_text, tokenize


def test_normalize_text_handles_markup_entities_and_space():
    assert normalize_text("<b>Great&nbsp;FILM</b>  \n") == "great film"


def test_tokenize_keeps_internal_apostrophe_and_drops_punctuation():
    assert tokenize("It's a GREAT-film!") == ["it's", "a", "great", "film"]


def test_tokenize_empty_text():
    assert tokenize("<br/> !!!") == []

