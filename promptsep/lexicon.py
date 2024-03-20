"""The sound-concept lexicon: words mapped to acoustic profiles.

The lexicon is the only piece of "knowledge" in promptsep. It is a small,
hand-written table that maps everyday words (``bird``, ``engine``, ``hiss``)
to the acoustic textures and frequency bands those sounds occupy. Keeping it
as plain data — rather than a learned model — is what makes the toolkit
offline-first and fully interpretable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

from .profile import AcousticProfile


@dataclass(frozen=True)
class Concept:
    """One named sound concept and the acoustic profile it maps to."""

    name: str
    aliases: tuple[str, ...]
    harmonic: float
    percussive: float
    noise: float
    center_hz: float
    width_octaves: float

    def to_profile(self) -> AcousticProfile:
        return AcousticProfile(
            harmonic=self.harmonic,
            percussive=self.percussive,
            noise=self.noise,
            center_hz=self.center_hz,
            width_octaves=self.width_octaves,
            labels=(self.name,),
        )


@dataclass
class Lexicon:
    """A collection of sound concepts loaded from JSON."""

    concepts: dict[str, Concept]
    _alias_index: dict[str, str] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        index: dict[str, str] = {}
        for concept in self.concepts.values():
            for alias in concept.aliases:
                index[alias.lower()] = concept.name
        self._alias_index = index

    @property
    def concept_names(self) -> list[str]:
        return sorted(self.concepts)

    def concept_for(self, token: str) -> Concept | None:
        """Return the concept a token names, or ``None`` if unknown."""
        name = self._alias_index.get(token.lower())
        return self.concepts[name] if name is not None else None

    def profile_for(self, token: str) -> AcousticProfile | None:
        """Return the acoustic profile a token names, if any."""
        concept = self.concept_for(token)
        return concept.to_profile() if concept is not None else None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Lexicon:
        concepts: dict[str, Concept] = {}
        for name, spec in data.get("concepts", {}).items():
            texture = spec.get("texture", {})
            band = spec.get("band", {})
            concepts[name] = Concept(
                name=name,
                aliases=tuple(spec.get("aliases", [name])),
                harmonic=float(texture.get("harmonic", 0.0)),
                percussive=float(texture.get("percussive", 0.0)),
                noise=float(texture.get("noise", 0.0)),
                center_hz=float(band.get("center_hz", 2000.0)),
                width_octaves=float(band.get("width_octaves", 4.0)),
            )
        return cls(concepts=concepts)


def load_lexicon(path: str | None = None) -> Lexicon:
    """Load a lexicon from ``path`` or the bundled default table."""
    if path is None:
        text = (
            resources.files("promptsep").joinpath("data", "lexicon.json").read_text(encoding="utf-8")
        )
    else:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    return Lexicon.from_dict(json.loads(text))
