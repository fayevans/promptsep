from __future__ import annotations

from promptsep.text.encoder import QueryEncoder


def test_single_concept() -> None:
    profile = QueryEncoder().encode("a steady tone")
    assert "tone" in profile.labels
    assert profile.harmonic == 1.0
    assert profile.percussive == 0.0


def test_noise_query_targets_noise() -> None:
    profile = QueryEncoder().encode("background static hiss")
    assert profile.noise == 1.0
    assert profile.harmonic == 0.0


def test_multiple_concepts_merge() -> None:
    profile = QueryEncoder().encode("birds and a drum")
    assert set(profile.labels) >= {"bird", "drum"}
    assert profile.percussive == 1.0


def test_unknown_query_is_neutral() -> None:
    profile = QueryEncoder().encode("quantum banana teleport")
    assert profile.is_neutral
