"""A tiny, deterministic tokenizer for separation queries.

Queries are short natural-language phrases such as "a low steady hum" or
"birds over static". No heavy NLP is needed: we lowercase, split on word
characters, drop filler words, and fold a handful of inflected forms onto the
words the lexicon knows about.
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Filler words that carry no acoustic meaning for a separation query.
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "some",
        "with",
        "and",
        "or",
        "that",
        "this",
        "is",
        "are",
        "be",
        "in",
        "on",
        "to",
        "it",
        "its",
        "my",
        "your",
        "just",
        "only",
        "all",
        "any",
        "over",
        "under",
        "from",
        "for",
        "me",
        "sound",
        "sounds",
        "audio",
        "please",
        "separate",
        "extract",
        "isolate",
        "keep",
        "remove",
        "get",
        "find",
        "out",
    }
)

# Inflected forms that are not already spelled out in the lexicon aliases.
_SYNONYMS = {
    "chirps": "chirp",
    "whistled": "whistle",
    "buzzing": "buzz",
    "rumbling": "rumble",
    "clicking": "click",
    "booming": "boom",
    "hisses": "hiss",
}


def normalize(text: str) -> str:
    """Lowercase and trim a raw query string."""
    return text.lower().strip()


def tokenize(text: str) -> list[str]:
    """Split a query into meaningful lowercase tokens.

    Filler words are dropped and a few inflected forms are folded onto their
    lexicon spelling so the encoder sees canonical tokens.
    """
    tokens = []
    for token in _TOKEN_RE.findall(normalize(text)):
        if token in _STOPWORDS:
            continue
        tokens.append(_SYNONYMS.get(token, token))
    return tokens
