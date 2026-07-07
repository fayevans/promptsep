from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from promptsep.audio_io import read_wav, write_wav
from promptsep.cli import main


def _write_mixture(path: Path) -> None:
    sr = 16000
    t = np.arange(sr) / sr
    tone = 0.5 * np.sin(2 * np.pi * 1000 * t)
    noise = 0.3 * np.random.default_rng(0).standard_normal(t.size)
    write_wav(path, tone + noise, sample_rate=sr)


def test_separate_writes_output(tmp_path: Path) -> None:
    mixture = tmp_path / "mix.wav"
    out = tmp_path / "out.wav"
    _write_mixture(mixture)

    code = main(["separate", str(mixture), "a steady tone", "-o", str(out)])
    assert code == 0
    assert out.exists()
    signal, sr = read_wav(out)
    assert sr == 16000
    assert signal.size > 0


def test_profile_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["profile", "a low hum"]) == 0
    printed = capsys.readouterr().out
    assert "labels" in printed
    assert "harmonic" in printed


def test_info_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["info"]) == 0
    printed = capsys.readouterr().out
    assert "concepts" in printed


def test_missing_command_errors() -> None:
    with pytest.raises(SystemExit):
        main([])
