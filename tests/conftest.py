"""Shared pytest fixtures for the promptsep test-suite."""

from __future__ import annotations

import numpy as np
import pytest

from promptsep.synth import harmonic_tone, make_mixture, white_noise

SAMPLE_RATE = 16000


@pytest.fixture
def sr() -> int:
    return SAMPLE_RATE


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture
def tone_noise_mixture() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A tone-plus-noise mixture with its ground-truth sources."""
    tone = harmonic_tone(880.0, 1.5, sample_rate=SAMPLE_RATE, amplitude=0.6)
    noise = white_noise(1.5, sample_rate=SAMPLE_RATE, amplitude=0.4, seed=7)
    mixture, (tone_ref, noise_ref) = make_mixture([tone, noise])
    return mixture, tone_ref, noise_ref
