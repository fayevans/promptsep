# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-07-07

The first public release.

### Added

- Language-queried separation via `separate()` and the `Separator` class.
- Interpretable query encoding: a lexicon of sound concepts and modifiers that
  compiles free text into an `AcousticProfile`.
- NumPy STFT/iSTFT with exact overlap-add reconstruction.
- Median-filtering HPSS with a soft three-way harmonic/percussive/residual
  split.
- Two masking methods: band-gated texture masking (`mask`) and NMF component
  selection (`nmf`).
- SI-SDR / SDR metrics and their improvement variants.
- A pluggable backend registry with an optional PyTorch FiLM backend.
- Command-line interface: `separate`, `profile`, and `info`.
- Standard-library WAV I/O and deterministic synthetic sources.
- Documentation, runnable examples, and a synthetic SI-SDR benchmark.

[Unreleased]: https://github.com/fayevans/promptsep/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/fayevans/promptsep/releases/tag/v0.1.0
