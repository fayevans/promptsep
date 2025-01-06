# Lexicon reference

The lexicon is the toolkit's dictionary: it maps everyday words to acoustic
profiles. It ships as JSON at `promptsep/data/lexicon.json` and is loaded with
`load_lexicon()`. Because it is plain data, you can extend it without touching
any code.

## Concepts

A **concept** binds a set of alias words to a texture and a frequency band.

```json
"bird": {
  "aliases": ["bird", "birds", "chirp", "chirping", "tweet"],
  "texture": {"harmonic": 0.9, "noise": 0.1},
  "band": {"center_hz": 4000, "width_octaves": 2.2}
}
```

- `aliases` — every word that should resolve to this concept.
- `texture` — how much `harmonic`, `percussive`, and `noise` energy to keep.
  Missing keys default to `0`.
- `band` — a log-frequency Gaussian: a `center_hz` and a `width_octaves`.

The bundled concepts cover common cases: `tone`, `whistle`, `voice`, `bird`,
`bell`, `engine`, `bass`, `drum`, `crowd`, `noise`. Run `promptsep info` to see
the current list.

## Modifiers

A **modifier** reshapes whatever concept it accompanies.

```json
"high":  {"band_shift": 2.0},
"harsh": {"texture": {"noise": 0.3}}
```

- `band_shift` multiplies the band centre (`2.0` shifts up an octave, `0.5`
  down).
- `texture` values are added to the profile's texture weights and re-clipped to
  `[0, 1]`.

Bundled modifiers include `high`, `bright`, `treble`, `sharp`, `low`, `deep`,
`bassy`, `soft`, `steady`, `tonal`, `harsh`, `gritty`.

## How a query is resolved

1. The query is tokenised and filler words are dropped.
2. Each token is looked up as a concept; matches are merged (texture union,
   band spanning).
3. Remaining tokens are looked up as modifiers and applied.
4. If nothing matches, the result is a neutral pass-through profile.

```
"a high steady whistle"
   -> concept: whistle (harmonic 1.0, band 3000 Hz)
   -> modifier: high    (band x2 -> 6000 Hz)
   -> modifier: steady  (harmonic +0.25, clipped to 1.0)
```

## Adding your own concepts

Copy the bundled file, add an entry, and load it explicitly:

```python
from promptsep import Separator, load_lexicon

lex = load_lexicon("my_lexicon.json")
sep = Separator(lexicon=lex)
```

Aliases are matched case-insensitively. If two concepts share an alias, the last
one defined wins, so keep alias sets disjoint.
