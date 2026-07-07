"""Analysis/synthesis windows and constant-overlap-add helpers."""

from __future__ import annotations

import numpy as np

_Array = np.ndarray


def hann(length: int, *, periodic: bool = True) -> _Array:
    """Return a Hann window.

    A *periodic* window (the default) is the right choice for spectral
    analysis, since it tiles seamlessly under overlap-add.
    """
    if length < 1:
        raise ValueError("window length must be positive")
    if length == 1:
        return np.ones(1, dtype=np.float64)
    denom = length if periodic else length - 1
    n = np.arange(length, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / denom)


def get_window(name: str, length: int, *, periodic: bool = True) -> _Array:
    """Look up a window function by name."""
    key = name.lower()
    if key in ("hann", "hanning"):
        return hann(length, periodic=periodic)
    if key in ("rect", "boxcar", "rectangular", "none"):
        return np.ones(length, dtype=np.float64)
    raise ValueError(f"unknown window {name!r}")


def cola_sum(window: _Array, hop: int, n_frames: int = 16) -> _Array:
    """Overlap-add the squared window at ``hop`` spacing.

    The steady-state region of the returned array is constant exactly when
    the window satisfies the constant-overlap-add (COLA) condition.
    """
    n = len(window)
    length = n + hop * (n_frames - 1)
    acc = np.zeros(length, dtype=np.float64)
    w2 = window**2
    for i in range(n_frames):
        acc[i * hop : i * hop + n] += w2
    return acc


def check_cola(window: _Array, hop: int, *, tol: float = 1e-6) -> bool:
    """Return ``True`` if ``window`` meets the COLA condition at ``hop``."""
    acc = cola_sum(window, hop, n_frames=16)
    n = len(window)
    interior = acc[n:-n]
    if interior.size == 0:
        return False
    return bool(np.ptp(interior) <= tol * np.max(interior))
