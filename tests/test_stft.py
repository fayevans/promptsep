from __future__ import annotations

import numpy as np
import pytest

from promptsep.stft import istft, magphase, stft
from promptsep.windows import check_cola, hann


@pytest.fixture
def signal() -> np.ndarray:
    rng = np.random.default_rng(0)
    t = np.arange(16000) / 16000.0
    tone = 0.4 * np.sin(2 * np.pi * 440 * t)
    return tone + 0.05 * rng.standard_normal(t.size)


def test_stft_shape(signal: np.ndarray) -> None:
    spec = stft(signal, n_fft=1024, hop_length=256)
    assert spec.shape[0] == 513
    assert spec.dtype == np.complex128


def test_reconstruction_is_near_exact(signal: np.ndarray) -> None:
    spec = stft(signal, n_fft=1024, hop_length=256)
    recon = istft(spec, n_fft=1024, hop_length=256, length=signal.size)
    err = np.linalg.norm(recon - signal) / np.linalg.norm(signal)
    assert err < 1e-6


def test_magphase_roundtrip(signal: np.ndarray) -> None:
    spec = stft(signal)
    mag, phase = magphase(spec)
    assert np.allclose(mag * phase, spec)


def test_hann_satisfies_cola_at_quarter_hop() -> None:
    assert check_cola(hann(1024), 256)


def test_stft_rejects_multichannel() -> None:
    with pytest.raises(ValueError):
        stft(np.zeros((2, 100)))


@pytest.mark.parametrize("n", [4097, 16123, 20001])
def test_reconstruction_handles_odd_lengths(n: int) -> None:
    x = np.random.default_rng(0).standard_normal(n)
    spec = stft(x, n_fft=1024, hop_length=256)
    recon = istft(spec, n_fft=1024, hop_length=256, length=n)
    err = np.linalg.norm(recon - x) / np.linalg.norm(x)
    assert err < 1e-6
