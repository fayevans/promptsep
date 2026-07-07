"""The acoustic profile: a compact, interpretable target description.

A query is compiled into an :class:`AcousticProfile` that says *what kind*
of energy to keep (harmonic / percussive / noise-like) and *where* in the
spectrum to keep it (a log-frequency band). The separator turns this profile
into a time-frequency mask. The representation is deliberately small so that
every field can be inspected and reasoned about by a human.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AcousticProfile:
    """Weights over acoustic textures plus a log-frequency band of interest.

    The three texture weights are independent gains in ``[0, 1]``; a weight of
    one keeps all energy of that texture, zero discards it. The default profile
    is *neutral* (keep everything, everywhere) and acts as a pass-through.
    """

    harmonic: float = 1.0
    percussive: float = 1.0
    noise: float = 1.0
    center_hz: float = 2000.0
    width_octaves: float = 5.0
    labels: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.center_hz <= 0:
            raise ValueError("center_hz must be positive")
        if self.width_octaves <= 0:
            raise ValueError("width_octaves must be positive")

    @classmethod
    def neutral(cls) -> AcousticProfile:
        """A broadband pass-through profile that keeps every bin."""
        return cls()

    @property
    def is_neutral(self) -> bool:
        """True when no concept was matched and the profile keeps everything."""
        return not self.labels
