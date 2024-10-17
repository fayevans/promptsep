from __future__ import annotations

import numpy as np
import pytest

from promptsep.backends import available_backends, get_backend, register_backend
from promptsep.config import SeparatorConfig
from promptsep.profile import AcousticProfile


def test_numpy_backend_available() -> None:
    assert "numpy" in available_backends()
    backend = get_backend("numpy")
    assert backend.name == "numpy"


def test_unknown_backend_raises() -> None:
    with pytest.raises(KeyError):
        get_backend("does-not-exist")


def test_numpy_backend_returns_valid_mask() -> None:
    rng = np.random.default_rng(0)
    mag = np.abs(rng.standard_normal((64, 40))) + 0.1
    freqs = np.linspace(0, 8000, 64)
    profile = AcousticProfile(harmonic=1.0, percussive=0.0, noise=0.0, labels=("tone",))
    mask = get_backend("numpy").mask(mag, profile, freqs, SeparatorConfig())
    assert mask.shape == mag.shape
    assert mask.min() >= 0.0 and mask.max() <= 1.0


def test_torch_backend_is_optional() -> None:
    torch = pytest.importorskip("torch")  # noqa: F841
    from promptsep.backends.torch_backend import TorchFilmBackend

    backend = TorchFilmBackend()
    register_backend(backend)
    assert "torch" in available_backends()
