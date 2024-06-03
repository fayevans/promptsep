"""Turn an acoustic profile into a soft time-frequency mask."""

from __future__ import annotations

import numpy as np

from .features import band_weights, texture_weights
from .profile import AcousticProfile

_Array = np.ndarray


def build_mask(
    mag: _Array,
    profile: AcousticProfile,
    freqs: _Array,
    *,
    kernel: int = 31,
    power: float = 2.0,
) -> _Array:
    """Score every time-frequency bin against ``profile``.

    Each bin's texture weights (harmonic / percussive / noise) are combined
    with the profile's texture preferences, then gated by the profile's
    log-frequency band. The result is a soft mask in ``[0, 1]``.
    """
    textures = texture_weights(mag, kernel=kernel, power=power)
    score = (
        profile.harmonic * textures["harmonic"]
        + profile.percussive * textures["percussive"]
        + profile.noise * textures["noise"]
    )
    band = band_weights(freqs, profile.center_hz, profile.width_octaves)
    return np.clip(band[:, None] * score, 0.0, 1.0)
