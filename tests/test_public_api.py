from __future__ import annotations

import importlib

import promptsep

EXPECTED = {
    "separate",
    "Separator",
    "AcousticProfile",
    "QueryEncoder",
    "Lexicon",
    "load_lexicon",
    "STFTConfig",
    "SeparatorConfig",
    "stft",
    "istft",
    "si_sdr",
    "sdr",
    "si_sdr_improvement",
    "sdr_improvement",
    "available_backends",
    "__version__",
}


def test_public_names_are_exported() -> None:
    assert set(promptsep.__all__) >= EXPECTED
    for name in EXPECTED:
        assert hasattr(promptsep, name), name


def test_all_names_are_importable() -> None:
    module = importlib.import_module("promptsep")
    for name in module.__all__:
        assert getattr(module, name) is not None


def test_numpy_backend_is_registered() -> None:
    assert "numpy" in promptsep.available_backends()
