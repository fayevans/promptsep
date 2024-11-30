# promptsep

[![CI](https://github.com/fayevans/promptsep/actions/workflows/ci.yml/badge.svg)](https://github.com/fayevans/promptsep/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

**Separate a target sound from a mixture using a natural-language query.**

`promptsep` is a small, interpretable toolkit for *language-queried audio
source separation* (LASS). You describe what you want to keep — `"a steady
tone"`, `"background hiss"`, `"a low hum"` — and it isolates that source from
the mixture. The core runs on NumPy alone, works fully offline, and every step
of the decision is inspectable rather than hidden inside learned weights.

```python
import numpy as np
from promptsep import separate

mixture, sr = ...  # your 16 kHz mono mixture as a NumPy array
tone = separate(mixture, "a clear steady tone", sample_rate=sr)
hiss = separate(mixture, "background static hiss", sample_rate=sr)
```

## Why another LASS toolkit?

Most LASS systems pair a large pretrained text/audio encoder (CLAP, BERT) with
a deep separation network. That is powerful but heavy: gigabytes of weights, a
GPU, and an opaque mask. `promptsep` takes the opposite stance:

- **Offline-first.** No model downloads, no network, no GPU. `pip install` and
  go.
- **NumPy core.** The only hard dependency is NumPy. PyTorch is optional and
  only enables an extra refinement backend.
- **Interpretable.** A query compiles into a small [`AcousticProfile`](docs/architecture.md)
  — texture weights (harmonic / percussive / noise) plus a log-frequency band.
  You can print it, tweak it, and see exactly why a bin was kept.
- **Reproducible.** Deterministic given a query and a seed. Synthetic sources
  are built in, so the whole pipeline is testable without any dataset.

It will not beat a trained neural model on messy real-world audio — that is not
the goal. It is a transparent, hackable baseline and a teaching tool.

## Install

```bash
pip install promptsep            # NumPy core only
pip install "promptsep[torch]"   # + optional PyTorch refinement backend
```

## Command line

```bash
# Separate and write <input>.a-steady-tone.wav next to the input
promptsep separate mixture.wav "a steady tone"

# Explicit output, NMF method, and a mask floor to soften artefacts
promptsep separate mixture.wav "background hiss" -o hiss.wav --method nmf --floor 0.1

# Inspect the acoustic profile a query compiles to
promptsep profile "a low steady hum"

# List the concepts and modifiers the lexicon understands
promptsep info
```

## How it works

1. **Query → profile.** The query is tokenised and matched against a small
   hand-written [lexicon](docs/lexicon.md) of sound concepts and modifiers,
   producing an `AcousticProfile`.
2. **Mixture → spectrogram.** A NumPy STFT (1024-point, 256 hop, Hann) with
   exact overlap-add reconstruction.
3. **Profile → mask.** Median-filtering HPSS splits each bin into harmonic /
   percussive / noise energy; the profile weights those textures and gates them
   by its frequency band to form a soft mask.
4. **Mask → waveform.** The mask is applied and inverted back to the time
   domain.

See [docs/architecture.md](docs/architecture.md) for the full pipeline and
[docs/design-notes.md](docs/design-notes.md) for the reasoning behind it.

## Documentation

- [Usage guide](docs/usage.md)
- [Architecture](docs/architecture.md)
- [Design notes](docs/design-notes.md)
- [API reference](docs/api-reference.md)
- [Lexicon reference](docs/lexicon.md)

## License

MIT © Lu Wenjing. See [LICENSE](LICENSE).
