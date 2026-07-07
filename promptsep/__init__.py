"""promptsep: language-queried audio source separation, NumPy core and offline-first."""

from __future__ import annotations

from .backends import available_backends
from .config import SeparatorConfig, STFTConfig
from .io import read_wav, write_wav
from .lexicon import Lexicon, load_lexicon
from .metrics import sdr, sdr_improvement, si_sdr, si_sdr_improvement
from .profile import AcousticProfile
from .separator import Separator, separate
from .stft import istft, stft
from .text.encoder import QueryEncoder

__version__ = "0.1.0"

__all__ = [
    "AcousticProfile",
    "Lexicon",
    "QueryEncoder",
    "STFTConfig",
    "Separator",
    "SeparatorConfig",
    "__version__",
    "available_backends",
    "istft",
    "load_lexicon",
    "read_wav",
    "sdr",
    "sdr_improvement",
    "separate",
    "si_sdr",
    "si_sdr_improvement",
    "stft",
    "write_wav",
]
