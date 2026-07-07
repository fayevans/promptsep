"""Compile a natural-language query into an :class:`AcousticProfile`."""

from __future__ import annotations

from ..lexicon import Lexicon, Modifier, load_lexicon
from ..profile import AcousticProfile
from .tokenizer import tokenize


class QueryEncoder:
    """Map free-text queries to acoustic profiles using the lexicon.

    The encoder is stateless apart from the lexicon it holds; calling
    :meth:`encode` on the same query always yields the same profile.
    """

    def __init__(self, lexicon: Lexicon | None = None) -> None:
        self.lexicon = lexicon if lexicon is not None else load_lexicon()

    def encode(self, query: str) -> AcousticProfile:
        """Return the acoustic profile described by ``query``.

        Concept words are merged into a base profile; modifier words then
        reshape it (shifting the band or nudging texture weights).
        """
        concepts = []
        modifiers = []
        for token in tokenize(query):
            profile = self.lexicon.profile_for(token)
            if profile is not None:
                concepts.append(profile)
                continue
            modifier = self.lexicon.modifier_for(token)
            if modifier is not None:
                modifiers.append(modifier)

        if not concepts and not modifiers:
            # Nothing in the query is understood; fall back to a pass-through
            # profile rather than muting the mixture.
            return AcousticProfile.neutral()

        base = AcousticProfile.merge(concepts)
        base = self._apply_modifiers(base, modifiers)
        return base.normalized()

    @staticmethod
    def _apply_modifiers(
        profile: AcousticProfile,
        modifiers: list[Modifier],
    ) -> AcousticProfile:
        for modifier in modifiers:
            if modifier.band_shift != 1.0:
                profile = profile.shift_band(modifier.band_shift)
            if modifier.harmonic or modifier.percussive or modifier.noise:
                profile = profile.add_texture(
                    harmonic=modifier.harmonic,
                    percussive=modifier.percussive,
                    noise=modifier.noise,
                )
        return profile
