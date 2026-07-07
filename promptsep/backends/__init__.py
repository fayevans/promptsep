"""Backend registry for mask estimators."""

from __future__ import annotations

from .base import Backend
from .numpy_backend import NumpyBackend

_REGISTRY: dict[str, Backend] = {}


def register_backend(backend: Backend) -> None:
    """Add a backend to the registry, keyed by its ``name``."""
    _REGISTRY[backend.name] = backend


def get_backend(name: str = "numpy") -> Backend:
    """Look up a backend by name."""
    if name not in _REGISTRY:
        raise KeyError(f"unknown backend {name!r}; available: {available_backends()}")
    return _REGISTRY[name]


def available_backends() -> list[str]:
    """Return the names of all registered backends."""
    return sorted(_REGISTRY)


register_backend(NumpyBackend())

__all__ = [
    "Backend",
    "NumpyBackend",
    "available_backends",
    "get_backend",
    "register_backend",
]
