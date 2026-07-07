"""Non-negative matrix factorisation and query-driven component selection.

An alternative to direct masking: factor the magnitude spectrogram into a
handful of additive parts, decide which parts match the query, and keep those.
This mirrors the interpretable NMF baselines used in the LASS literature.
"""

from __future__ import annotations

import numpy as np

from .features import band_weights
from .profile import AcousticProfile

_Array = np.ndarray


def kl_divergence(target: _Array, estimate: _Array, *, eps: float = 1e-8) -> float:
    """Generalised Kullback-Leibler divergence between two non-negative arrays."""
    t = np.clip(target, eps, None)
    e = np.clip(estimate, eps, None)
    return float(np.sum(t * np.log(t / e) - t + e))


def nmf(
    matrix: _Array,
    n_components: int,
    *,
    n_iter: int = 120,
    beta: float = 1.0,
    random_state: int = 0,
    tol: float = 1e-4,
    eps: float = 1e-8,
) -> tuple[_Array, _Array, list[float]]:
    """Factor a non-negative ``matrix`` into ``W @ H`` via multiplicative updates.

    ``beta`` selects the divergence: ``2`` is Euclidean, ``1`` is
    Kullback-Leibler and ``0`` is Itakura-Saito. Iteration stops early once the
    relative improvement in the KL cost drops below ``tol``. Returns the basis
    ``W`` of shape ``(F, K)``, the activations ``H`` of shape ``(K, T)`` and the
    per-iteration cost history.
    """
    value = np.asarray(matrix, dtype=np.float64)
    value = np.clip(value, 0.0, None)
    n_freqs, n_frames = value.shape

    rng = np.random.default_rng(random_state)
    basis = rng.random((n_freqs, n_components)) + eps
    activation = rng.random((n_components, n_frames)) + eps

    history: list[float] = []
    for _ in range(n_iter):
        estimate = basis @ activation + eps
        activation = activation * (
            (basis.T @ (estimate ** (beta - 2.0) * value))
            / (basis.T @ estimate ** (beta - 1.0) + eps)
        )
        estimate = basis @ activation + eps
        basis = basis * (
            ((estimate ** (beta - 2.0) * value) @ activation.T)
            / (estimate ** (beta - 1.0) @ activation.T + eps)
        )
        cost = kl_divergence(value, basis @ activation, eps=eps)
        history.append(cost)
        if len(history) > 1:
            improvement = (history[-2] - cost) / (abs(history[-2]) + eps)
            if 0.0 <= improvement < tol:
                break
    return basis, activation, history


def _component_scores(
    basis: _Array,
    activation: _Array,
    profile: AcousticProfile,
    freqs: _Array,
    *,
    eps: float = 1e-8,
) -> _Array:
    """Score each NMF component by how well it matches ``profile``.

    Interpretable proxies are used for texture: a *peaky* basis is harmonic, a
    *flat* basis is noise-like, and a *spiky* activation is percussive. The
    scores are gated by how much of each component's energy falls inside the
    profile's band.
    """
    n_components = basis.shape[1]
    band = band_weights(freqs, profile.center_hz, profile.width_octaves)
    scores = np.zeros(n_components, dtype=np.float64)

    for k in range(n_components):
        w = basis[:, k] + eps
        h = activation[k, :] + eps
        flatness = float(np.exp(np.mean(np.log(w))) / np.mean(w))
        harmonic = 1.0 - flatness
        noise = flatness
        crest = float(h.max() / (h.mean() + eps))
        percussive = float(np.clip((crest - 1.0) / 8.0, 0.0, 1.0))
        overlap = float((w * band).sum() / (w.sum() + eps))
        scores[k] = overlap * (
            profile.harmonic * harmonic + profile.percussive * percussive + profile.noise * noise
        )

    peak = scores.max()
    if peak > 0.0:
        scores = scores / peak
    return scores


def nmf_mask(
    mag: _Array,
    profile: AcousticProfile,
    freqs: _Array,
    *,
    n_components: int = 8,
    n_iter: int = 120,
    random_state: int = 0,
    eps: float = 1e-8,
) -> _Array:
    """Build a soft mask by keeping the NMF components that match ``profile``."""
    mag = np.asarray(mag, dtype=np.float64)
    if mag.size == 0 or float(mag.sum()) <= eps:
        # A silent (or empty) spectrogram has nothing to separate; return a
        # zero mask rather than dividing near-zero energies.
        return np.zeros_like(mag)
    basis, activation, _ = nmf(
        mag,
        n_components,
        n_iter=n_iter,
        random_state=random_state,
        eps=eps,
    )
    scores = _component_scores(basis, activation, profile, freqs, eps=eps)
    weighted = (basis * scores) @ activation
    total = basis @ activation + eps
    return np.clip(weighted / total, 0.0, 1.0)
