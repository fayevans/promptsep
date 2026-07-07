"""The default, dependency-light NumPy masking backend."""

from __future__ import annotations

import numpy as np

from ..config import SeparatorConfig
from ..masking import build_mask
from ..nmf import nmf_mask
from ..profile import AcousticProfile

_Array = np.ndarray


class NumpyBackend:
    """Builds masks with pure-NumPy HPSS masking or NMF component selection."""

    name = "numpy"

    def mask(
        self,
        mag: _Array,
        profile: AcousticProfile,
        freqs: _Array,
        config: SeparatorConfig,
    ) -> _Array:
        if config.method == "nmf":
            return nmf_mask(
                mag,
                profile,
                freqs,
                n_components=config.nmf_components,
                n_iter=config.nmf_iterations,
                random_state=config.random_state,
            )
        return build_mask(
            mag,
            profile,
            freqs,
            kernel=config.hpss_kernel,
            power=config.hpss_power,
            mask_power=config.mask_power,
            floor=config.mask_floor,
            smooth_frames=config.smooth_frames,
        )
