from __future__ import annotations

from pathlib import Path

import numpy as np

from promptsep.audio_io import read_wav, write_wav


def test_wav_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    t = np.arange(8000) / 16000.0
    signal = 0.6 * np.sin(2 * np.pi * 220 * t) + 0.05 * rng.standard_normal(t.size)
    path = tmp_path / "clip.wav"

    write_wav(path, signal, sample_rate=16000)
    loaded, sr = read_wav(path)

    assert sr == 16000
    assert loaded.size == signal.size
    # 16-bit quantisation error stays below one LSB.
    assert np.max(np.abs(loaded - signal)) < 2e-4


def test_write_clips_out_of_range(tmp_path: Path) -> None:
    path = tmp_path / "loud.wav"
    write_wav(path, np.array([2.0, -2.0, 0.0]), sample_rate=8000)
    loaded, _ = read_wav(path)
    assert loaded.max() <= 1.0
    assert loaded.min() >= -1.0
