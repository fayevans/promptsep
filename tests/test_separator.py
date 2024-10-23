from __future__ import annotations

import numpy as np
import pytest

from promptsep.metrics import si_sdr_improvement
from promptsep.separator import Separator, separate

SR = 16000


def _harmonic_tone(seconds: float = 2.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return 0.6 * (
        np.sin(2 * np.pi * 1000 * t)
        + 0.4 * np.sin(2 * np.pi * 2000 * t)
        + 0.2 * np.sin(2 * np.pi * 3000 * t)
    )


def _white_noise(seconds: float = 2.0, seed: int = 0) -> np.ndarray:
    n = int(seconds * SR)
    return 0.5 * np.random.default_rng(seed).standard_normal(n)


def test_tone_query_recovers_tone() -> None:
    tone, noise = _harmonic_tone(), _white_noise()
    mixture = tone + noise
    estimate = separate(mixture, "a steady tone", sample_rate=SR)
    assert si_sdr_improvement(estimate, mixture, tone) > 5.0


def test_noise_query_recovers_noise() -> None:
    tone, noise = _harmonic_tone(), _white_noise()
    mixture = tone + noise
    estimate = separate(mixture, "background static hiss", sample_rate=SR)
    assert si_sdr_improvement(estimate, mixture, noise) > 4.0


def test_output_length_matches_input() -> None:
    mixture = _harmonic_tone() + _white_noise()
    estimate = separate(mixture, "a tone", sample_rate=SR)
    assert estimate.shape == mixture.shape


def test_separator_is_reusable() -> None:
    sep = Separator()
    mixture = _harmonic_tone() + _white_noise(seed=3)
    first = sep.separate(mixture, "a tone")
    second = sep.separate(mixture, "a tone")
    assert np.array_equal(first, second)


@pytest.mark.parametrize(
    ("query", "which"),
    [
        ("a steady tone", "tone"),
        ("a clear hum", "tone"),
        ("background static", "noise"),
        ("hiss", "noise"),
    ],
)
def test_queries_recover_their_target(query: str, which: str) -> None:
    tone, noise = _harmonic_tone(), _white_noise()
    mixture = tone + noise
    reference = tone if which == "tone" else noise
    estimate = separate(mixture, query, sample_rate=SR)
    assert si_sdr_improvement(estimate, mixture, reference) > 3.0


def test_profile_query_bypasses_encoder() -> None:
    from promptsep import AcousticProfile

    tone, noise = _harmonic_tone(), _white_noise()
    mixture = tone + noise
    profile = AcousticProfile(harmonic=1.0, percussive=0.0, noise=0.0, labels=("tone",))
    estimate = Separator().separate(mixture, profile)
    assert si_sdr_improvement(estimate, mixture, tone) > 3.0
