"""The separator: query in, isolated waveform out."""

from __future__ import annotations

import numpy as np

from .config import SeparatorConfig, STFTConfig
from .features import fft_frequencies
from .lexicon import Lexicon
from .masking import build_mask
from .nmf import nmf_mask
from .profile import AcousticProfile
from .stft import istft, stft
from .text.encoder import QueryEncoder

_Array = np.ndarray


class Separator:
    """Separate a target described by a query from a mixture waveform.

    The separator is configured once and can be reused across many mixtures.
    A query may be free text (compiled by the :class:`QueryEncoder`) or a
    ready-made :class:`AcousticProfile`.
    """

    def __init__(
        self,
        config: SeparatorConfig | None = None,
        *,
        lexicon: Lexicon | None = None,
    ) -> None:
        self.config = config if config is not None else SeparatorConfig()
        self.encoder = QueryEncoder(lexicon)

    def profile_for(self, query: str | AcousticProfile) -> AcousticProfile:
        """Resolve a query into an :class:`AcousticProfile`."""
        if isinstance(query, AcousticProfile):
            return query
        return self.encoder.encode(query)

    def separate(
        self,
        mixture: _Array,
        query: str | AcousticProfile,
        *,
        sample_rate: int | None = None,
    ) -> _Array:
        """Return the waveform of the target described by ``query``."""
        cfg = self.config
        sr = sample_rate if sample_rate is not None else cfg.stft.sample_rate
        profile = self.profile_for(query)

        x = np.asarray(mixture, dtype=np.float64)
        spec = stft(
            x,
            n_fft=cfg.stft.n_fft,
            hop_length=cfg.stft.hop_length,
            window=cfg.stft.window,
            center=cfg.stft.center,
        )
        mag = np.abs(spec)
        freqs = fft_frequencies(sr, cfg.stft.n_fft)
        mask = self._mask(mag, profile, freqs)
        return istft(
            spec * mask,
            n_fft=cfg.stft.n_fft,
            hop_length=cfg.stft.hop_length,
            window=cfg.stft.window,
            center=cfg.stft.center,
            length=x.size,
        )

    def _mask(self, mag: _Array, profile: AcousticProfile, freqs: _Array) -> _Array:
        cfg = self.config
        if cfg.method == "nmf":
            return nmf_mask(
                mag,
                profile,
                freqs,
                n_components=cfg.nmf_components,
                n_iter=cfg.nmf_iterations,
                random_state=cfg.random_state,
            )
        return build_mask(
            mag,
            profile,
            freqs,
            kernel=cfg.hpss_kernel,
            power=cfg.hpss_power,
            mask_power=cfg.mask_power,
            floor=cfg.mask_floor,
            smooth_frames=cfg.smooth_frames,
        )


def separate(
    mixture: _Array,
    query: str | AcousticProfile,
    *,
    sample_rate: int = 16000,
    method: str = "mask",
    lexicon: Lexicon | None = None,
) -> _Array:
    """Convenience wrapper: separate ``query`` from ``mixture`` in one call."""
    config = SeparatorConfig(stft=STFTConfig(sample_rate=sample_rate), method=method)
    return Separator(config, lexicon=lexicon).separate(mixture, query, sample_rate=sample_rate)
