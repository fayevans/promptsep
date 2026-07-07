"""Compile a natural-language query into an :class:`AcousticProfile`."""

from __future__ import annotations

from ..lexicon import Lexicon, load_lexicon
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
        """Return the acoustic profile described by ``query``."""
        matched = []
        for token in tokenize(query):
            profile = self.lexicon.profile_for(token)
            if profile is not None:
                matched.append(profile)
        return AcousticProfile.merge(matched)
