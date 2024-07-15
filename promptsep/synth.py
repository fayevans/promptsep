"""Deterministic synthetic sources for offline demos, tests and benchmarks.

Real LASS datasets are large and require downloads. These generators let the
toolkit be exercised end-to-end with no network access and fully reproducible
inputs, which suits the offline-first goal.
"""

from __future__ import annotations

import numpy as np

_Array = np.ndarray


def _time(duration: float, sample_rate: int) -> _Array:
    return np.arange(int(round(duration * sample_rate))) / sample_rate


def tone(
    freq: float,
    duration: float,
    *,
    sample_rate: int = 16000,
    amplitude: float = 0.5,
) -> _Array:
    """A pure sinusoid."""
    return amplitude * np.sin(2 * np.pi * freq * _time(duration, sample_rate))


def harmonic_tone(
    freq: float,
    duration: float,
    *,
    sample_rate: int = 16000,
    amplitude: float = 0.5,
    n_harmonics: int = 4,
    decay: float = 0.5,
) -> _Array:
    """A tonal source: a fundamental plus geometrically decaying harmonics."""
    t = _time(duration, sample_rate)
    out = np.zeros_like(t)
    for k in range(1, n_harmonics + 1):
        out += (decay ** (k - 1)) * np.sin(2 * np.pi * freq * k * t)
    peak = float(np.max(np.abs(out)))
    if peak > 0.0:
        out = out / peak
    return amplitude * out


def white_noise(
    duration: float,
    *,
    sample_rate: int = 16000,
    amplitude: float = 0.5,
    seed: int = 0,
) -> _Array:
    """Gaussian white noise with a fixed seed for reproducibility."""
    n = int(round(duration * sample_rate))
    return amplitude * np.random.default_rng(seed).standard_normal(n)


def chirp(
    f0: float,
    f1: float,
    duration: float,
    *,
    sample_rate: int = 16000,
    amplitude: float = 0.5,
) -> _Array:
    """A linear frequency sweep from ``f0`` to ``f1``."""
    t = _time(duration, sample_rate)
    rate = (f1 - f0) / max(duration, 1e-8)
    phase = 2 * np.pi * (f0 * t + 0.5 * rate * t**2)
    return amplitude * np.sin(phase)


def clicks(
    duration: float,
    *,
    sample_rate: int = 16000,
    amplitude: float = 0.8,
    rate: float = 8.0,
) -> _Array:
    """A train of broadband impulses at ``rate`` clicks per second."""
    n = int(round(duration * sample_rate))
    out = np.zeros(n)
    step = max(int(sample_rate / rate), 1)
    out[::step] = amplitude
    return out
