# Usage guide

This guide covers the Python API and the command-line interface. Everything
here runs offline with only NumPy installed.

## Installation

```bash
pip install promptsep
```

For the optional PyTorch refinement backend:

```bash
pip install "promptsep[torch]"
```

## A first separation

`promptsep` works on mono NumPy arrays. If you have a WAV file, use the bundled
reader (16-bit PCM, downmixed to mono):

```python
from promptsep import read_wav, write_wav, separate

mixture, sr = read_wav("street.wav")
voice = separate(mixture, "a person talking", sample_rate=sr)
write_wav("voice.wav", voice, sample_rate=sr)
```

`separate()` is the one-call entry point. For repeated calls, build a
`Separator` once and reuse it:

```python
from promptsep import Separator, SeparatorConfig, STFTConfig

sep = Separator(SeparatorConfig(stft=STFTConfig(sample_rate=sr)))
a = sep.separate(mixture, "a steady tone")
b = sep.separate(mixture, "background hiss")
```

## Choosing a method

Two masking methods are available:

| Method | How it works | Good for |
| --- | --- | --- |
| `mask` (default) | HPSS textures gated by a frequency band | Fast, robust, the sensible default |
| `nmf` | NMF factorisation with query-matched components | Overlapping tonal/noisy sources |

```python
sep = Separator(SeparatorConfig(method="nmf", nmf_components=10))
```

## Tuning the mask

The most useful knobs on `SeparatorConfig`:

- `mask_power` — sharpens the mask. Higher values are more aggressive
  (default `2.0`).
- `mask_floor` — leaves a fraction of the mixture in every bin, which reduces
  "musical noise" artefacts at the cost of some bleed (default `0.0`).
- `smooth_frames` — median-filters the mask over time to remove flicker.

```python
cfg = SeparatorConfig(mask_power=3.0, mask_floor=0.1, smooth_frames=5)
```

## Inspecting a query

You never have to guess what a query does. Compile it to a profile and read it:

```python
from promptsep import QueryEncoder

profile = QueryEncoder().encode("a low steady hum")
print(profile)
# AcousticProfile(harmonic=1.0, percussive=0.0, noise=0.0,
#                 center_hz=350.0, width_octaves=4.0, labels=('tone',))
```

Or from the shell:

```bash
promptsep profile "a low steady hum"
promptsep info          # list known concepts and modifiers
```

## Measuring quality

When you have a ground-truth reference, use the metrics module:

```python
from promptsep import si_sdr_improvement

gain = si_sdr_improvement(estimate, mixture, reference)
print(f"{gain:.1f} dB improvement")
```

See [examples/](../examples) for complete, runnable scripts.
