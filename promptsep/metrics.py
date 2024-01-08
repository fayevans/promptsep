"""Objective separation metrics: SDR and scale-invariant SDR."""

from __future__ import annotations

import numpy as np

_Array = np.ndarray


def _align(a: _Array, b: _Array) -> tuple[_Array, _Array]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = min(a.size, b.size)
    return a[:n], b[:n]


def si_sdr(estimate: _Array, reference: _Array, *, eps: float = 1e-8) -> float:
    """Scale-invariant signal-to-distortion ratio in decibels.

    The estimate is orthogonally projected onto the reference before the
    error is measured, so the result does not depend on the gain of the
    estimate. Higher is better.
    """
    est, ref = _align(estimate, reference)
    ref_energy = float(np.dot(ref, ref)) + eps
    scale = float(np.dot(est, ref)) / ref_energy
    projection = scale * ref
    noise = est - projection
    ratio = (float(np.dot(projection, projection)) + eps) / (float(np.dot(noise, noise)) + eps)
    return 10.0 * float(np.log10(ratio))


def sdr(estimate: _Array, reference: _Array, *, eps: float = 1e-8) -> float:
    """Plain signal-to-distortion ratio in decibels."""
    est, ref = _align(estimate, reference)
    signal = float(np.dot(ref, ref)) + eps
    distortion = float(np.dot(ref - est, ref - est)) + eps
    return 10.0 * float(np.log10(signal / distortion))


def si_sdr_improvement(estimate: _Array, mixture: _Array, reference: _Array) -> float:
    """SI-SDR of the estimate minus SI-SDR of the untouched mixture."""
    return si_sdr(estimate, reference) - si_sdr(mixture, reference)


def sdr_improvement(estimate: _Array, mixture: _Array, reference: _Array) -> float:
    """SDR of the estimate minus SDR of the untouched mixture."""
    return sdr(estimate, reference) - sdr(mixture, reference)
