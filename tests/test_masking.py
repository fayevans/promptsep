from __future__ import annotations

import numpy as np

from promptsep.features import fft_frequencies
from promptsep.masking import build_mask
from promptsep.profile import AcousticProfile
from promptsep.stft import stft


def _tone_plus_noise() -> np.ndarray:
    rng = np.random.default_rng(11)
    t = np.arange(32000) / 16000.0
    tone = 0.6 * np.sin(2 * np.pi * 1000 * t)
    noise = 0.3 * rng.standard_normal(t.size)
    return tone + noise


def test_mask_shape_and_range() -> None:
    mag = np.abs(stft(_tone_plus_noise()))
    freqs = fft_frequencies(16000, 1024)
    mask = build_mask(mag, AcousticProfile.neutral(), freqs)
    assert mask.shape == mag.shape
    assert mask.min() >= 0.0
    assert mask.max() <= 1.0


def test_harmonic_profile_favours_tone_bin() -> None:
    mag = np.abs(stft(_tone_plus_noise()))
    freqs = fft_frequencies(16000, 1024)
    profile = AcousticProfile(
        harmonic=1.0, percussive=0.0, noise=0.0, center_hz=1000.0, width_octaves=2.0
    )
    mask = build_mask(mag, profile, freqs)
    tone_bin = int(np.argmin(np.abs(freqs - 1000.0)))
    far_bin = int(np.argmin(np.abs(freqs - 7000.0)))
    assert mask[tone_bin].mean() > mask[far_bin].mean()


def test_floor_lifts_minimum() -> None:
    mag = np.abs(stft(_tone_plus_noise()))
    freqs = fft_frequencies(16000, 1024)
    profile = AcousticProfile(harmonic=1.0, percussive=0.0, noise=0.0, labels=("tone",))
    mask = build_mask(mag, profile, freqs, floor=0.1)
    assert mask.min() >= 0.1 - 1e-9


def test_neutral_profile_keeps_most_energy() -> None:
    mag = np.abs(stft(_tone_plus_noise()))
    freqs = fft_frequencies(16000, 1024)
    mask = build_mask(mag, AcousticProfile.neutral(), freqs, mask_power=1.0)
    # A neutral profile should pass a large fraction of the energy through.
    kept = float((mask * mag).sum() / mag.sum())
    assert kept > 0.4


def test_mask_power_sharpens_contrast() -> None:
    mag = np.abs(stft(_tone_plus_noise()))
    freqs = fft_frequencies(16000, 1024)
    profile = AcousticProfile(harmonic=1.0, percussive=0.0, noise=0.0, labels=("tone",))
    soft = build_mask(mag, profile, freqs, mask_power=1.0)
    sharp = build_mask(mag, profile, freqs, mask_power=4.0)
    # Sharpening pushes mid-range values towards zero, lowering the mean.
    assert sharp.mean() <= soft.mean() + 1e-9


def test_smoothing_reduces_frame_variance() -> None:
    mag = np.abs(stft(_tone_plus_noise()))
    freqs = fft_frequencies(16000, 1024)
    profile = AcousticProfile(harmonic=1.0, percussive=0.0, noise=0.0, labels=("tone",))
    rough = build_mask(mag, profile, freqs, smooth_frames=0)
    smooth = build_mask(mag, profile, freqs, smooth_frames=9)
    rough_var = float(np.diff(rough, axis=1).var())
    smooth_var = float(np.diff(smooth, axis=1).var())
    assert smooth_var <= rough_var
