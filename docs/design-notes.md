# Design notes

Some of the reasoning and trade-offs behind `promptsep`. This is the "why"
document; [architecture.md](architecture.md) is the "what".

## Why interpretable instead of neural?

The state-of-the-art LASS systems condition a deep separation network (ResUNet,
UNet) on a pretrained joint text–audio embedding (CLAP). They work well but come
with real costs: hundreds of megabytes to gigabytes of weights, a practical need
for a GPU, and a mask you cannot reason about.

I wanted the opposite trade-off for a class of use cases — teaching, quick
baselines, reproducible experiments, constrained/offline environments — where
transparency and zero setup matter more than the last few dB of SI-SDR. So the
whole system is built around a representation a person can read: the
`AcousticProfile`.

## The AcousticProfile

Instead of a 512-dimensional embedding, a query becomes six interpretable
numbers:

- three **texture weights** — how much harmonic, percussive, and noise-like
  energy to keep;
- a **log-frequency band** — a centre and a width in octaves.

This is coarse on purpose. It cannot express "the second violin" but it can
express "a high sustained tone" or "low rumble", which covers a surprising range
of everyday separation requests. And because it is just data, you can construct
one by hand and skip the text front-end entirely.

## Why HPSS for textures?

Harmonic/percussive separation via median filtering (Fitzgerald, 2010) is a
well-understood, parameter-light way to score whether a time-frequency bin
belongs to a sustained tone or a transient. I extended the usual two-way split
to a soft three-way split by treating bins where neither estimate dominates as
"residual" (noise-like) energy. Those three weights map cleanly onto the three
texture dimensions of the profile.

## Why offer NMF as well?

Band-gated HPSS masking is fast and robust but it is a per-bin decision. When
two sources overlap heavily in both time and frequency, a parts-based model can
do better. β-divergence NMF factors the spectrogram into additive components;
each component is then scored against the profile using interpretable proxies
(basis flatness for harmonic-vs-noise, activation crest factor for
percussiveness, band overlap for frequency). It is slower and seed-dependent, so
it is opt-in rather than the default.

## The STFT

Reconstruction quality matters: any error in the analysis/synthesis path shows
up as a noise floor that caps achievable SI-SDR. The inverse transform
normalises by the overlapped squared window rather than assuming perfect COLA,
so reconstruction is exact to floating-point precision for arbitrary signal
lengths — including lengths that are not a multiple of the hop, which an early
version silently truncated (see the tail-coverage fix).

## Reproducibility and testing

There is no dataset dependency. The `synth` module generates deterministic
tones, chirps, clicks and seeded noise, and `make_mixture` combines them with
known ground truth. That means the headline claim — "separation improves
SI-SDR" — is asserted directly in CI on every push, not just demonstrated in a
notebook.

## Known limitations

- Coarse control: the lexicon is small and the profile is low-dimensional.
- No source counting: it keeps energy matching the query, it does not decide how
  many sources are present.
- Real recordings with reverberation and overlapping speech are hard for a
  per-bin masker; this is a baseline, not a solved problem.
