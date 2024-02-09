from __future__ import annotations

import math

import pytest

from promptsep.profile import AcousticProfile


def test_default_is_neutral() -> None:
    p = AcousticProfile.neutral()
    assert p.is_neutral
    assert p.harmonic == p.percussive == p.noise == 1.0


def test_rejects_bad_band() -> None:
    with pytest.raises(ValueError):
        AcousticProfile(center_hz=0.0)


def test_merge_unions_textures() -> None:
    tone = AcousticProfile(harmonic=1.0, percussive=0.0, noise=0.0, labels=("tone",))
    drum = AcousticProfile(harmonic=0.0, percussive=1.0, noise=0.0, labels=("drum",))
    merged = AcousticProfile.merge([tone, drum])
    assert merged.harmonic == 1.0
    assert merged.percussive == 1.0
    assert set(merged.labels) == {"tone", "drum"}


def test_merge_band_is_geometric_mean() -> None:
    a = AcousticProfile(center_hz=500.0, labels=("a",))
    b = AcousticProfile(center_hz=2000.0, labels=("b",))
    merged = AcousticProfile.merge([a, b])
    assert merged.center_hz == pytest.approx(math.sqrt(500.0 * 2000.0))


def test_normalized_clips_and_falls_back() -> None:
    clipped = AcousticProfile(harmonic=2.0, percussive=-1.0, noise=0.0).normalized()
    assert clipped.harmonic == 1.0
    assert clipped.percussive == 0.0
    dead = AcousticProfile(harmonic=0.0, percussive=0.0, noise=0.0).normalized()
    assert dead.is_neutral


def test_shift_band() -> None:
    p = AcousticProfile(center_hz=1000.0, labels=("x",)).shift_band(2.0)
    assert p.center_hz == 2000.0
