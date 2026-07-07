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
        # Reflect padding needs at least ``pad`` samples to mirror; fall back
        # to zero padding for very short inputs.
        x = np.pad(x, pad, mode="reflect") if x.size > pad else np.pad(x, pad, mode="constant")
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))

    # Pad the tail so the final samples fall inside a full analysis frame;
    # without this the last (partial) hop would be silently dropped.
    n_frames = 1 + (x.size - n_fft) // hop_length
    covered = n_fft + hop_length * (n_frames - 1)
    if covered < x.size:
        extra = hop_length - (x.size - covered) % hop_length
        x = np.pad(x, (0, extra))

    frames = sliding_window_view(x, n_fft)[::hop_length]
    return np.fft.rfft(frames * win, axis=-1).T


def istft(
    spec: _Array,
    *,
    n_fft: int = 1024,
    hop_length: int = 256,
    window: str = "hann",
    center: bool = True,
    length: int | None = None,
) -> _Array:
    """Invert an STFT via weighted overlap-add.

    Uses the same window for analysis and synthesis and normalises by the
    overlapped window energy, so reconstruction is exact up to float error
    whenever every output sample is covered by at least one frame.
    """
    spec = np.asarray(spec)
    if spec.ndim != 2:
        raise ValueError("istft expects a 2-D spectrogram")

    win = get_window(window, n_fft)
    frames = np.fft.irfft(spec.T, n=n_fft, axis=-1)
    n_frames = frames.shape[0]
    expected = n_fft + hop_length * (n_frames - 1)

    out = np.zeros(expected, dtype=np.float64)
    norm = np.zeros(expected, dtype=np.float64)
    w2 = win**2
    for i in range(n_frames):
        start = i * hop_length
        out[start : start + n_fft] += frames[i] * win
        norm[start : start + n_fft] += w2

    out = np.divide(out, norm, out=np.zeros_like(out), where=norm > 1e-10)
    if center:
        out = out[n_fft // 2 :]
    if length is not None:
        out = np.pad(out, (0, length - out.size)) if out.size < length else out[:length]
    return out


def magphase(spec: _Array) -> tuple[_Array, _Array]:
    """Split a complex spectrogram into magnitude and unit-modulus phase."""
    mag = np.abs(spec)
    phase = np.exp(1j * np.angle(spec))
    return mag, phase
