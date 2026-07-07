"""Turn an acoustic profile into a soft time-frequency mask."""

from __future__ import annotations

import numpy as np

from .features import band_weights, texture_weights
from .hpss import median_filter_1d
from .profile import AcousticProfile

_Array = np.ndarray


def build_mask(
    mag: _Array,
    profile: AcousticProfile,
    freqs: _Array,
    *,
    kernel: int = 31,
    power: float = 2.0,
    mask_power: float = 2.0,
    floor: float = 0.0,
    smooth_frames: int = 0,
) -> _Array:
    """Score every time-frequency bin against ``profile``.

    Each bin's texture weights (harmonic / percussive / noise) are combined
    with the profile's texture preferences, then gated by the profile's
    log-frequency band. ``mask_power`` sharpens the contrast (a soft
    temperature), ``floor`` leaves a little of the mixture through to avoid
    musical-noise artefacts, and ``smooth_frames`` median-filters the mask
    over time to suppress flicker. The result is a soft mask in ``[0, 1]``.
    """
    textures = texture_weights(mag, kernel=kernel, power=power)
    score = (
        profile.harmonic * textures["harmonic"]
        + profile.percussive * textures["percussive"]
        + profile.noise * textures["noise"]
    )
    band = band_weights(freqs, profile.center_hz, profile.width_octaves)
    mask = np.clip(band[:, None] * score, 0.0, 1.0)

    if mask_power != 1.0:
        mask = mask**mask_power
    if floor > 0.0:
        mask = floor + (1.0 - floor) * mask
    if smooth_frames > 1:
        mask = median_filter_1d(mask, smooth_frames, axis=1)
    return mask
