"""The separator: query in, isolated waveform out."""

from __future__ import annotations

import numpy as np

from .backends import Backend, get_backend
from .config import SeparatorConfig, STFTConfig
from .features import fft_frequencies
from .lexicon import Lexicon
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
        backend: str | Backend = "numpy",
    ) -> None:
        self.config = config if config is not None else SeparatorConfig()
        self.encoder = QueryEncoder(lexicon)
        self.backend = get_backend(backend) if isinstance(backend, str) else backend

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
        mask = self.backend.mask(mag, profile, freqs, cfg)
        return istft(
            spec * mask,
            n_fft=cfg.stft.n_fft,
            hop_length=cfg.stft.hop_length,
            window=cfg.stft.window,
            center=cfg.stft.center,
            length=x.size,
        )


def separate(
    mixture: _Array,
    query: str | AcousticProfile,
    *,
    sample_rate: int = 16000,
    method: str = "mask",
    backend: str = "numpy",
    lexicon: Lexicon | None = None,
) -> _Array:
    """Convenience wrapper: separate ``query`` from ``mixture`` in one call."""
    config = SeparatorConfig(stft=STFTConfig(sample_rate=sample_rate), method=method)
    engine = Separator(config, lexicon=lexicon, backend=backend)
    return engine.separate(mixture, query, sample_rate=sample_rate)
