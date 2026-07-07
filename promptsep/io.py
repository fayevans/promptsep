"""Minimal WAV I/O built on the Python standard library.

Only 16-bit PCM is written; reading also accepts 8- and 32-bit PCM. Multi
channel files are downmixed to mono. No third-party audio dependency is
required, which keeps promptsep usable in a bare NumPy environment.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

_Array = np.ndarray


def write_wav(path: str | Path, signal: _Array, sample_rate: int = 16000) -> None:
    """Write a mono float signal in ``[-1, 1]`` as 16-bit PCM."""
    x = np.asarray(signal, dtype=np.float64).ravel()
    clipped = np.clip(x, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate))
        wav.writeframes(pcm.tobytes())


def read_wav(path: str | Path) -> tuple[_Array, int]:
    """Read a WAV file and return ``(signal, sample_rate)`` as float mono."""
    with wave.open(str(path), "rb") as wav:
        n_channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())

    if sample_width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sample_width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sample_width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"unsupported sample width: {sample_width} bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, sample_rate
