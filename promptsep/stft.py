"""A small, dependency-light short-time Fourier transform."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .windows import get_window

_Array = np.ndarray


def stft(
    signal: _Array,
    *,
    n_fft: int = 1024,
    hop_length: int = 256,
    window: str = "hann",
    center: bool = True,
) -> _Array:
    """Compute the one-sided STFT of a mono signal.

    Returns a complex array of shape ``(n_fft // 2 + 1, n_frames)``.
    """
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("stft expects a mono 1-D signal")
    if n_fft <= 0 or hop_length <= 0:
        raise ValueError("n_fft and hop_length must be positive")

    win = get_window(window, n_fft)
    pad = n_fft // 2
    if center:
        mode = "reflect" if x.size > pad else "constant"
        x = np.pad(x, pad, mode=mode)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))

    frames = sliding_window_view(x, n_fft)[::hop_length]
    return np.fft.rfft(frames * win, axis=-1).T
