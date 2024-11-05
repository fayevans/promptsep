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


def test_high_modifier_raises_band_over_deep() -> None:
    encoder = QueryEncoder()
    high = encoder.encode("high whistle")
    deep = encoder.encode("deep whistle")
    assert high.center_hz > deep.center_hz


def test_harsh_modifier_adds_noise() -> None:
    encoder = QueryEncoder()
    plain = encoder.encode("a tone")
    harsh = encoder.encode("a harsh tone")
    assert harsh.noise > plain.noise


def test_modifier_only_query_shifts_neutral_band() -> None:
    encoder = QueryEncoder()
    neutral = encoder.encode("")
    bright = encoder.encode("bright")
    assert bright.center_hz > neutral.center_hz


def test_query_is_case_insensitive() -> None:
    encoder = QueryEncoder()
    lower = encoder.encode("a high whistle")
    upper = encoder.encode("A HIGH WHISTLE")
    assert lower.center_hz == upper.center_hz
    assert lower.labels == upper.labels
