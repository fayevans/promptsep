# API reference

Everything below is importable from the top-level `promptsep` package.

## Top-level functions

### `separate(mixture, query, *, sample_rate=16000, method="mask", backend="numpy", lexicon=None)`

Separate the target described by `query` from `mixture` and return the isolated
waveform. `query` may be a string or a pre-built `AcousticProfile`.

### `stft(signal, *, n_fft=1024, hop_length=256, window="hann", center=True)`
### `istft(spec, *, n_fft=1024, hop_length=256, window="hann", center=True, length=None)`

Forward and inverse short-time Fourier transform. `istft` reconstructs to
floating-point precision when the window meets the COLA condition.

### `si_sdr(estimate, reference)` · `sdr(estimate, reference)`
### `si_sdr_improvement(estimate, mixture, reference)` · `sdr_improvement(estimate, mixture, reference)`

Objective metrics in decibels. The `_improvement` variants subtract the score of
the untouched mixture.

### `read_wav(path)` · `write_wav(path, signal, sample_rate=16000)`

Standard-library WAV I/O. `read_wav` returns `(signal, sample_rate)`.

### `load_lexicon(path=None)`

Load the bundled lexicon or a custom JSON table.

### `available_backends()`

List registered mask-estimator backends.

## Classes

### `Separator(config=None, *, lexicon=None, backend="numpy")`

Reusable separator.

- `separate(mixture, query, *, sample_rate=None) -> ndarray`
- `profile_for(query) -> AcousticProfile`

### `QueryEncoder(lexicon=None)`

- `encode(query: str) -> AcousticProfile`

### `AcousticProfile(harmonic=1.0, percussive=1.0, noise=1.0, center_hz=2000.0, width_octaves=5.0, labels=())`

Frozen dataclass. Notable members:

- `neutral()` — a broadband pass-through profile.
- `is_neutral` — whether any concept matched.
- `merge(profiles)` — combine several profiles (texture union, band span).
- `shift_band(factor)`, `with_band(center, width)`, `add_texture(...)`,
  `normalized()`.

### `STFTConfig(n_fft=1024, hop_length=256, window="hann", center=True, sample_rate=16000)`

Frozen dataclass. Properties: `n_freqs`, `overlap`.

### `SeparatorConfig(stft=..., method="mask", mask_power=2.0, mask_floor=0.0, smooth_frames=0, hpss_kernel=31, hpss_power=2.0, nmf_components=8, nmf_iterations=120, random_state=0)`

Frozen dataclass holding all separator parameters.

### `Lexicon`

- `concept_for(token)`, `profile_for(token)`, `modifier_for(token)`
- `concept_names`, `concepts`, `modifiers`

## Submodules

- `promptsep.hpss` — `hpss_masks`, `hpss_components`, `median_filter_1d`
- `promptsep.features` — `fft_frequencies`, `band_weights`, `log_gaussian`,
  `texture_weights`, `spectral_centroid`, `spectral_flatness`
- `promptsep.masking` — `build_mask`
- `promptsep.nmf` — `nmf`, `nmf_mask`, `kl_divergence`
- `promptsep.synth` — `tone`, `harmonic_tone`, `white_noise`, `chirp`,
  `clicks`, `make_mixture`
