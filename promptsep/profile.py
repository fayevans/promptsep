"""The acoustic profile: a compact, interpretable target description.

A query is compiled into an :class:`AcousticProfile` that says *what kind*
of energy to keep (harmonic / percussive / noise-like) and *where* in the
spectrum to keep it (a log-frequency band). The separator turns this profile
into a time-frequency mask. The representation is deliberately small so that
every field can be inspected and reasoned about by a human.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace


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

    def with_band(self, center_hz: float, width_octaves: float) -> AcousticProfile:
        """Return a copy with a different frequency band."""
        return replace(self, center_hz=center_hz, width_octaves=width_octaves)

    def shift_band(self, factor: float) -> AcousticProfile:
        """Multiply the band centre by ``factor`` (used by tone modifiers)."""
        return replace(self, center_hz=self.center_hz * factor)

    @classmethod
    def merge(cls, profiles: Sequence[AcousticProfile]) -> AcousticProfile:
        """Combine several concept profiles into one.

        Texture weights are unioned with ``max`` (keep anything any concept
        wants), while the band is widened to span all concept centres so the
        merged profile covers each of them.
        """
        items = list(profiles)
        if not items:
            return cls.neutral()
        if len(items) == 1:
            return items[0]

        harmonic = max(p.harmonic for p in items)
        percussive = max(p.percussive for p in items)
        noise = max(p.noise for p in items)

        log_centers = [math.log2(p.center_hz) for p in items]
        center = 2.0 ** (sum(log_centers) / len(log_centers))
        spread = max(log_centers) - min(log_centers)
        width = max(max(p.width_octaves for p in items), spread + 1.0)

        labels = tuple(label for p in items for label in p.labels)
        return cls(harmonic, percussive, noise, center, width, labels)

    def add_texture(
        self,
        *,
        harmonic: float = 0.0,
        percussive: float = 0.0,
        noise: float = 0.0,
    ) -> AcousticProfile:
        """Return a copy with texture weights nudged and re-clipped to [0, 1]."""
        return replace(
            self,
            harmonic=_clip01(self.harmonic + harmonic),
            percussive=_clip01(self.percussive + percussive),
            noise=_clip01(self.noise + noise),
        )

    def normalized(self) -> AcousticProfile:
        """Clip texture weights to ``[0, 1]`` and clamp the band centre.

        If clipping would leave every texture weight at zero the profile is
        reset to neutral, since a mask of all zeros is never what a caller
        wants.
        """
        harmonic = _clip01(self.harmonic)
        percussive = _clip01(self.percussive)
        noise = _clip01(self.noise)
        if max(harmonic, percussive, noise) <= 0.0:
            return AcousticProfile.neutral()
        center = min(max(self.center_hz, 1.0), 1e6)
        return replace(
            self,
            harmonic=harmonic,
            percussive=percussive,
            noise=noise,
            center_hz=center,
        )


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))
