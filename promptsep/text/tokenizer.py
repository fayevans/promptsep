"""A tiny, deterministic tokenizer for separation queries.

Queries are short natural-language phrases such as "a low steady hum" or
"birds over static". No heavy NLP is needed: we lowercase, split on word
characters, drop filler words, and fold a handful of inflected forms onto the
words the lexicon knows about.
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> str:
    """Lowercase and trim a raw query string."""
    return text.lower().strip()


def tokenize(text: str) -> list[str]:
    """Split a query into lowercase word tokens."""
    return _TOKEN_RE.findall(normalize(text))
