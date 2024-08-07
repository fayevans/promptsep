"""The backend protocol: how a mask estimator plugs into the separator."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ..config import SeparatorConfig
from ..profile import AcousticProfile

_Array = np.ndarray


class Backend(Protocol):
    """A mask estimator.

    A backend turns a magnitude spectrogram and a query profile into a soft
    time-frequency mask. The NumPy backend is always available; the optional
    Torch backend swaps in a learned estimator with the same interface.
    """

    name: str

    def mask(
        self,
        mag: _Array,
        profile: AcousticProfile,
        freqs: _Array,
        config: SeparatorConfig,
    ) -> _Array:
        """Return a soft mask in ``[0, 1]`` with the same shape as ``mag``."""
        ...
