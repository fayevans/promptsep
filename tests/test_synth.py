from __future__ import annotations

import numpy as np

from promptsep.synth import clicks, harmonic_tone, make_mixture, tone, white_noise


def test_tone_length_and_peak_frequency() -> None:
    sr = 16000
    signal = tone(1000.0, 1.0, sample_rate=sr)
    assert signal.size == sr
    spectrum = np.abs(np.fft.rfft(signal))
    peak_hz = np.fft.rfftfreq(signal.size, 1 / sr)[int(np.argmax(spectrum))]
    assert abs(peak_hz - 1000.0) < 5.0


def test_white_noise_is_reproducible() -> None:
    a = white_noise(0.5, seed=1)
    b = white_noise(0.5, seed=1)
    assert np.array_equal(a, b)


def test_clicks_are_sparse() -> None:
    signal = clicks(1.0, sample_rate=16000, rate=8.0)
    assert np.count_nonzero(signal) == 8


def test_make_mixture_sums_and_pads() -> None:
    short = tone(440.0, 0.5)
    long = harmonic_tone(220.0, 1.0)
    mixture, parts = make_mixture([short, long])
    assert mixture.size == long.size
    assert all(part.size == long.size for part in parts)
    assert np.allclose(mixture, parts[0] + parts[1])
