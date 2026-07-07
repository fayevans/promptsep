# Architecture

`promptsep` is a pipeline of small, independent stages. Data flows in one
direction: a text query and a mixture waveform go in, an isolated waveform comes
out. Each stage is a plain function or a small class you can test in isolation.

```
   query text                     mixture waveform
       |                                 |
       v                                 v
 +-----------+                     +-----------+
 | tokenizer |                     |   STFT    |
 +-----------+                     +-----------+
       |                                 |
       v                                 v
 +-----------+                     magnitude + phase
 |  lexicon  |                           |
 +-----------+                           |
       |                                 |
       v                                 |
 AcousticProfile  ------+                |
                        v                v
                   +-------------------------+
                   |        backend          |
                   |  (mask / nmf builder)   |
                   +-------------------------+
                                |
                                v
                          soft TF mask
                                |
                                v
                     spec * mask -> iSTFT
                                |
                                v
                        isolated waveform
```

## Stages

### Text front-end (`promptsep.text`)

- `tokenizer.py` — lowercases, strips filler words, folds a few inflected
  forms. Deliberately tiny; no external NLP.
- `encoder.py` — the `QueryEncoder` matches tokens against the lexicon,
  merging concept profiles and applying modifier words.

### Knowledge (`promptsep.lexicon`, `promptsep.profile`)

- `lexicon.py` — a JSON-backed table of **concepts** (`bird`, `engine`,
  `noise`) and **modifiers** (`high`, `deep`, `harsh`). This is the only
  domain knowledge in the system, and it is plain data.
- `profile.py` — the `AcousticProfile`: three texture weights (harmonic,
  percussive, noise) and a log-frequency band. Profiles merge, shift and
  normalise with simple algebra.

### Signal front-end (`promptsep.stft`, `promptsep.windows`)

- A one-sided STFT built on `numpy.fft` and a strided framing view, with an
  overlap-add inverse that reconstructs to floating-point precision when the
  window satisfies the COLA condition.

### Analysis (`promptsep.hpss`, `promptsep.features`)

- `hpss.py` — median-filtering harmonic/percussive separation, extended to a
  soft three-way split (harmonic / percussive / residual) that partitions the
  energy at every bin.
- `features.py` — the log-frequency band kernel and per-frame spectral
  descriptors.

### Masking (`promptsep.masking`, `promptsep.nmf`)

- `masking.py` — combines texture weights with the profile's band into a soft
  mask, with sharpening, a floor, and optional temporal smoothing.
- `nmf.py` — the alternative path: β-divergence NMF plus interpretable
  component scoring.

### Backends (`promptsep.backends`)

A thin registry so the mask builder is pluggable. The `numpy` backend is always
present; the optional `torch` backend refines the NumPy mask with a FiLM gate.

### Orchestration (`promptsep.separator`)

`Separator` wires the stages together: encode the query, transform the mixture,
ask the backend for a mask, apply it, invert. The module-level `separate()`
helper is a one-call convenience wrapper.

## Design constraints

- **NumPy is the only required dependency.** Anything heavier is optional and
  behind a backend.
- **No hidden state.** Given a query and a seed, output is deterministic.
- **Every intermediate is inspectable** — profiles, masks and spectrograms are
  all plain arrays or dataclasses.
