"""Non-negative matrix factorisation and query-driven component selection.

An alternative to direct masking: factor the magnitude spectrogram into a
handful of additive parts, decide which parts match the query, and keep those.
This mirrors the interpretable NMF baselines used in the LASS literature.
"""

from __future__ import annotations

import numpy as np

_Array = np.ndarray


def nmf(
    matrix: _Array,
    n_components: int,
    *,
    n_iter: int = 120,
    beta: float = 1.0,
    random_state: int = 0,
    eps: float = 1e-8,
) -> tuple[_Array, _Array]:
    """Factor a non-negative ``matrix`` into ``W @ H`` via multiplicative updates.

    ``beta`` selects the divergence: ``2`` is Euclidean, ``1`` is
    Kullback-Leibler and ``0`` is Itakura-Saito. Returns the basis ``W`` of
    shape ``(F, K)`` and the activations ``H`` of shape ``(K, T)``.
    """
    value = np.asarray(matrix, dtype=np.float64)
    value = np.clip(value, 0.0, None)
    n_freqs, n_frames = value.shape

    rng = np.random.default_rng(random_state)
    basis = rng.random((n_freqs, n_components)) + eps
    activation = rng.random((n_components, n_frames)) + eps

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
    return basis, activation
