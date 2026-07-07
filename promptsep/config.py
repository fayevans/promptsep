"""Configuration objects for the STFT front-end and the separator."""

from __future__ import annotations

from dataclasses import dataclass, field

_METHODS = ("mask", "nmf")


@dataclass(frozen=True)
class STFTConfig:
    """Parameters for the short-time Fourier transform front-end.

    Defaults follow common LASS practice: a 1024-point transform with a
    256-sample hop (75% overlap) over 16 kHz audio.
    """

    n_fft: int = 1024
    hop_length: int = 256
    window: str = "hann"
    center: bool = True
    sample_rate: int = 16000

    def __post_init__(self) -> None:
        if self.n_fft <= 0:
            raise ValueError("n_fft must be positive")
        if not 0 < self.hop_length <= self.n_fft:
            raise ValueError("hop_length must be in (0, n_fft]")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")

    @property
    def n_freqs(self) -> int:
        """Number of frequency bins in the one-sided spectrum."""
        return self.n_fft // 2 + 1

    @property
    def overlap(self) -> float:
        """Fractional overlap between adjacent analysis frames."""
        return 1.0 - self.hop_length / self.n_fft


@dataclass(frozen=True)
class SeparatorConfig:
    """Top-level configuration for :class:`promptsep.separator.Separator`."""

    stft: STFTConfig = field(default_factory=STFTConfig)
    method: str = "mask"
    mask_power: float = 2.0
    mask_floor: float = 0.0
    smooth_frames: int = 0
    hpss_kernel: int = 31
    hpss_power: float = 2.0
    nmf_components: int = 8
    nmf_iterations: int = 120
    random_state: int = 0

    def __post_init__(self) -> None:
        if self.method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}, got {self.method!r}")
        if self.mask_power <= 0:
            raise ValueError("mask_power must be positive")
        if not 0.0 <= self.mask_floor <= 1.0:
            raise ValueError("mask_floor must lie in [0, 1]")
        if self.smooth_frames < 0:
            raise ValueError("smooth_frames must be non-negative")
        if self.nmf_components < 1:
            raise ValueError("nmf_components must be at least 1")
