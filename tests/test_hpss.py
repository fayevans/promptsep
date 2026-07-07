from __future__ import annotations

import numpy as np

from promptsep.hpss import hpss_components
from promptsep.stft import stft


def _mag(signal: np.ndarray) -> np.ndarray:
    return np.abs(stft(signal, n_fft=1024, hop_length=256))


def test_steady_tone_is_harmonic() -> None:
    t = np.arange(32000) / 16000.0
    tone = np.sin(2 * np.pi * 1000 * t)
    harm, perc, res = hpss_components(_mag(tone), kernel=31)
    # Energy-weighted: where the tone lives, harmonic should dominate.
    weight = _mag(tone)
    hm = float((harm * weight).sum() / weight.sum())
    pm = float((perc * weight).sum() / weight.sum())
    assert hm > pm
    assert hm > 0.5


def test_clicks_are_percussive() -> None:
    x = np.zeros(32000)
    x[::2000] = 1.0  # broadband impulses spread in time
    weight = _mag(x)
    harm, perc, res = hpss_components(weight, kernel=31)
    pm = float((perc * weight).sum() / weight.sum())
    hm = float((harm * weight).sum() / weight.sum())
    assert pm > hm


def test_white_noise_is_residual() -> None:
    rng = np.random.default_rng(7)
    noise = rng.standard_normal(32000)
    harm, perc, res = hpss_components(_mag(noise), kernel=31)
    assert float(res.mean()) > float(harm.mean())
    assert float(res.mean()) > float(perc.mean())
