from __future__ import annotations

import pytest

from promptsep.config import SeparatorConfig, STFTConfig


def test_stft_defaults() -> None:
    cfg = STFTConfig()
    assert cfg.n_freqs == 513
    assert cfg.overlap == pytest.approx(0.75)


def test_stft_rejects_bad_hop() -> None:
    with pytest.raises(ValueError):
        STFTConfig(n_fft=512, hop_length=1024)


def test_separator_defaults() -> None:
    cfg = SeparatorConfig()
    assert cfg.method == "mask"
    assert cfg.stft.n_fft == 1024


@pytest.mark.parametrize("method", ["mask", "nmf"])
def test_separator_accepts_known_methods(method: str) -> None:
    assert SeparatorConfig(method=method).method == method


def test_separator_rejects_unknown_method() -> None:
    with pytest.raises(ValueError):
        SeparatorConfig(method="magic")


def test_separator_rejects_out_of_range_floor() -> None:
    with pytest.raises(ValueError):
        SeparatorConfig(mask_floor=1.5)
