from __future__ import annotations

from promptsep.text.tokenizer import normalize, tokenize


def test_normalize_lowercases_and_trims() -> None:
    assert normalize("  A Loud HUM ") == "a loud hum"


def test_tokenize_drops_stopwords() -> None:
    assert tokenize("separate the sound of a bird") == ["bird"]


def test_tokenize_keeps_content_words_in_order() -> None:
    assert tokenize("low steady hum") == ["low", "steady", "hum"]


def test_tokenize_folds_synonyms() -> None:
    assert tokenize("chirps and hisses") == ["chirp", "hiss"]


def test_tokenize_handles_punctuation() -> None:
    assert tokenize("birds, over static!") == ["birds", "static"]
