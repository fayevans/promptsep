"""Time-frequency features used to build query-conditioned masks."""

from __future__ import annotations

import numpy as np

from .hpss import hpss_components

_Array = np.ndarray


def fft_frequencies(sample_rate: int, n_fft: int) -> _Array:
    """Centre frequency (Hz) of each one-sided rFFT bin."""
    return np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)


def log_gaussian(values: _Array, center: float, width_octaves: float) -> _Array:
    """A Gaussian in log2 space, evaluated at positive ``values``.

    Non-positive entries map to zero. This is the shared kernel behind the
    frequency-band emphasis and any other octave-scaled weighting.
    """
    values = np.asarray(values, dtype=np.float64)
    out = np.zeros_like(values)
    positive = values > 0
    log_v = np.log2(values[positive])
    log_c = np.log2(center)
    out[positive] = np.exp(-0.5 * ((log_v - log_c) / width_octaves) ** 2)
    return out


def band_weights(freqs: _Array, center_hz: float, width_octaves: float) -> _Array:
    """A smooth log-frequency band emphasis in ``[0, 1]``.

    The weight is a Gaussian in log2-frequency centred at ``center_hz`` with a
    standard deviation of ``width_octaves`` octaves, so it degrades gracefully
    towards the band edges instead of imposing a hard cutoff. The DC bin is
    always given zero weight.
    """
    return log_gaussian(freqs, center_hz, width_octaves)


def texture_weights(
    mag: _Array,
    *,
    kernel: int = 31,
    power: float = 2.0,
) -> dict[str, _Array]:
    """Per-bin harmonic / percussive / noise weights from HPSS.

    Returns a mapping keyed by texture name so callers can combine the
    components by the names used in :class:`~promptsep.profile.AcousticProfile`.
    """
    harm, perc, noise = hpss_components(mag, kernel=kernel, power=power)
    return {"harmonic": harm, "percussive": perc, "noise": noise}


def spectral_centroid(mag: _Array, freqs: _Array, *, eps: float = 1e-8) -> _Array:
    """Per-frame magnitude-weighted mean frequency (Hz)."""
    energy = mag.sum(axis=0) + eps
    return (freqs[:, None] * mag).sum(axis=0) / energy


def spectral_flatness(mag: _Array, *, eps: float = 1e-8) -> _Array:
    """Per-frame ratio of geometric to arithmetic mean (Wiener entropy).

    Values near one indicate noise-like frames; values near zero indicate
    tonal frames.
    """
    power = mag**2 + eps
    geometric = np.exp(np.log(power).mean(axis=0))
    arithmetic = power.mean(axis=0)
    return geometric / arithmetic


def spectral_rolloff(mag: _Array, freqs: _Array, *, fraction: float = 0.85) -> _Array:
    """Per-frame frequency below which ``fraction`` of the energy lies."""
    cumulative = np.cumsum(mag, axis=0)
    totals = cumulative[-1] + 1e-8
    thresholds = fraction * totals
    indices = (cumulative < thresholds).sum(axis=0)
    indices = np.clip(indices, 0, len(freqs) - 1)
    return freqs[indices]
