from __future__ import annotations

import numpy as np

from promptsep.features import (
    band_weights,
    fft_frequencies,
    spectral_centroid,
    spectral_flatness,
    texture_weights,
)
from promptsep.stft import stft


def test_band_weights_peak_at_center() -> None:
    freqs = fft_frequencies(16000, 1024)
    w = band_weights(freqs, center_hz=1000.0, width_octaves=1.0)
    peak = freqs[int(np.argmax(w))]
    assert abs(peak - 1000.0) < 50.0
    assert w[0] == 0.0  # DC always suppressed
    assert np.all((w >= 0) & (w <= 1))


def test_texture_weights_sum_to_one() -> None:
    t = np.arange(16000) / 16000.0
    mag = np.abs(stft(np.sin(2 * np.pi * 500 * t)))
    tex = texture_weights(mag)
    total = tex["harmonic"] + tex["percussive"] + tex["noise"]
    assert np.allclose(total, 1.0, atol=1e-4)


def test_spectral_centroid_tracks_frequency() -> None:
    freqs = fft_frequencies(16000, 1024)
    t = np.arange(16000) / 16000.0
    low = spectral_centroid(np.abs(stft(np.sin(2 * np.pi * 300 * t))), freqs).mean()
    high = spectral_centroid(np.abs(stft(np.sin(2 * np.pi * 4000 * t))), freqs).mean()
    assert high > low


def test_flatness_higher_for_noise() -> None:
    t = np.arange(16000) / 16000.0
    tone = spectral_flatness(np.abs(stft(np.sin(2 * np.pi * 1000 * t)))).mean()
    noise = spectral_flatness(np.abs(stft(np.random.default_rng(0).standard_normal(16000)))).mean()
    assert noise > tone
