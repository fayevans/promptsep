from __future__ import annotations

import json

import pytest

from promptsep.lexicon import Lexicon, load_lexicon


@pytest.fixture(scope="module")
def lexicon() -> Lexicon:
    return load_lexicon()


def test_bundled_lexicon_loads(lexicon: Lexicon) -> None:
    assert "tone" in lexicon.concepts
    assert "noise" in lexicon.concepts
    assert len(lexicon.concept_names) >= 8


def test_alias_lookup_is_case_insensitive(lexicon: Lexicon) -> None:
    assert lexicon.concept_for("Hiss").name == "noise"
    assert lexicon.concept_for("CHIRPING").name == "bird"


def test_unknown_token_returns_none(lexicon: Lexicon) -> None:
    assert lexicon.concept_for("banana") is None
    assert lexicon.profile_for("banana") is None


def test_profile_carries_label(lexicon: Lexicon) -> None:
    profile = lexicon.profile_for("drum")
    assert profile is not None
    assert profile.percussive == 1.0
    assert profile.labels == ("drum",)


def test_modifiers_present(lexicon: Lexicon) -> None:
    high = lexicon.modifier_for("high")
    assert high is not None
    assert high.band_shift > 1.0
    assert lexicon.modifier_for("deep").band_shift < 1.0


def test_from_dict_roundtrips_minimal() -> None:
    spec = json.loads('{"concepts": {"x": {"aliases": ["x"], "texture": {"noise": 1.0}}}}')
    lex = Lexicon.from_dict(spec)
    assert lex.concept_for("x").noise == 1.0
    assert lex.modifier_for("x") is None
