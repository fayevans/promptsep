"""Median-filtering harmonic/percussive source separation (Fitzgerald, 2010).

A magnitude spectrogram is smoothed along time to estimate its *harmonic*
part (stable, tonal energy) and along frequency to estimate its *percussive*
part (broadband, transient energy). The two estimates are turned into soft
masks by a power-ratio, following the standard Wiener-style formulation.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_Array = np.ndarray


def median_filter_1d(x: _Array, size: int, axis: int) -> _Array:
    """Reflect-padded 1-D median filter along ``axis``.

    ``size`` is rounded up to the next odd number so the window stays centred.
    """
    if size < 2:
        return x.astype(np.float64, copy=True)
    if size % 2 == 0:
        size += 1
    pad = size // 2
    pad_width = [(0, 0)] * x.ndim
    pad_width[axis] = (pad, pad)
    padded = np.pad(x, pad_width, mode="reflect")
    windows = sliding_window_view(padded, size, axis=axis)
    return np.median(windows, axis=-1)


def hpss_masks(
    mag: _Array,
    *,
    kernel: int = 31,
    power: float = 2.0,
    eps: float = 1e-8,
) -> tuple[_Array, _Array]:
    """Return soft harmonic and percussive masks for a magnitude spectrogram."""
    harmonic = median_filter_1d(mag, kernel, axis=1)
    percussive = median_filter_1d(mag, kernel, axis=0)
    harm_p = harmonic**power
    perc_p = percussive**power
    total = harm_p + perc_p + eps
    return harm_p / total, perc_p / total
