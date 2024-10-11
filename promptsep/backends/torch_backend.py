"""An optional PyTorch backend using FiLM-conditioned mask refinement.

This backend is entirely optional: importing it without PyTorch installed
raises :class:`BackendUnavailable`, and the toolkit stays fully functional on
the NumPy core alone. It takes the interpretable NumPy mask as a prior and
refines it with a small feature-wise linear modulation (FiLM) step driven by
the query profile, mirroring how neural LASS models condition on text.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config import SeparatorConfig
from ..masking import build_mask
from ..profile import AcousticProfile

_Array = np.ndarray


class BackendUnavailable(RuntimeError):
    """Raised when the Torch backend is requested but PyTorch is missing."""


def _import_torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised only without torch
        raise BackendUnavailable(
            "the torch backend requires PyTorch; install with `pip install promptsep[torch]`"
        ) from exc
    return torch


class TorchFilmBackend:
    """Refine the NumPy mask prior with a FiLM gate conditioned on the query."""

    name = "torch"

    def __init__(self, strength: float = 0.5) -> None:
        self._torch = _import_torch()
        self.strength = float(strength)

    def mask(
        self,
        mag: _Array,
        profile: AcousticProfile,
        freqs: _Array,
        config: SeparatorConfig,
    ) -> _Array:
        torch = self._torch
        prior = build_mask(
            mag,
            profile,
            freqs,
            kernel=config.hpss_kernel,
            power=config.hpss_power,
            mask_power=config.mask_power,
            floor=config.mask_floor,
            smooth_frames=config.smooth_frames,
        )
        tensor = torch.as_tensor(prior, dtype=torch.float32)

        # FiLM conditioning: scale/shift derived from the profile textures.
        gamma = 1.0 + self.strength * (profile.harmonic - profile.noise)
        beta = self.strength * (profile.percussive - 0.5)
        refined = torch.sigmoid(gamma * (tensor - 0.5) * 4.0 + beta)
        blended = (1.0 - self.strength) * tensor + self.strength * refined
        return blended.clamp(0.0, 1.0).cpu().numpy().astype(np.float64)
