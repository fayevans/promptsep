"""Time-frequency features used to build query-conditioned masks."""

from __future__ import annotations

import numpy as np

from .hpss import hpss_components

_Array = np.ndarray


def fft_frequencies(sample_rate: int, n_fft: int) -> _Array:
    """Centre frequency (Hz) of each one-sided rFFT bin."""
    return np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)


def band_weights(freqs: _Array, center_hz: float, width_octaves: float) -> _Array:
    """A smooth log-frequency band emphasis in ``[0, 1]``.

    The weight is a Gaussian in log2-frequency centred at ``center_hz`` with a
    standard deviation of ``width_octaves`` octaves, so it degrades gracefully
    towards the band edges instead of imposing a hard cutoff. The DC bin is
    always given zero weight.
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    weights = np.zeros_like(freqs)
    positive = freqs > 0
    log_f = np.log2(freqs[positive])
    log_c = np.log2(center_hz)
    weights[positive] = np.exp(-0.5 * ((log_f - log_c) / width_octaves) ** 2)
    return weights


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
