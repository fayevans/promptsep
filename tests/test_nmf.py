from __future__ import annotations

import numpy as np

from promptsep.features import fft_frequencies
from promptsep.nmf import kl_divergence, nmf, nmf_mask
from promptsep.profile import AcousticProfile
from promptsep.stft import stft


def test_factorisation_reduces_cost() -> None:
    rng = np.random.default_rng(0)
    w = rng.random((40, 3))
    h = rng.random((3, 60))
    matrix = w @ h
    basis, activation, history = nmf(matrix, 3, n_iter=100, random_state=1)
    assert basis.shape == (40, 3)
    assert activation.shape == (3, 60)
    assert history[-1] < history[0]


def test_kl_divergence_zero_for_equal() -> None:
    x = np.abs(np.random.default_rng(2).random((10, 10))) + 0.1
    assert kl_divergence(x, x) < 1e-6


def test_nmf_mask_is_valid() -> None:
    t = np.arange(16000) / 16000.0
    mag = np.abs(stft(np.sin(2 * np.pi * 800 * t)))
    freqs = fft_frequencies(16000, 1024)
    profile = AcousticProfile(harmonic=1.0, percussive=0.0, noise=0.0, labels=("tone",))
    mask = nmf_mask(mag, profile, freqs, n_components=6, n_iter=60)
    assert mask.shape == mag.shape
    assert mask.min() >= 0.0
    assert mask.max() <= 1.0


def test_nmf_mask_handles_silence() -> None:
    freqs = fft_frequencies(16000, 1024)
    silent = np.zeros((513, 40))
    profile = AcousticProfile(harmonic=1.0, percussive=0.0, noise=0.0, labels=("tone",))
    mask = nmf_mask(silent, profile, freqs, n_components=4, n_iter=10)
    assert np.all(mask == 0.0)
    assert not np.isnan(mask).any()
