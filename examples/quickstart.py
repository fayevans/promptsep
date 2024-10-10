"""Quickstart: build a two-source mixture and pull each source back out.

Run with::

    python examples/quickstart.py

No audio files or network access are needed — the mixture is synthesised.
"""

from __future__ import annotations

from promptsep import separate, si_sdr_improvement
from promptsep.synth import harmonic_tone, make_mixture, white_noise

SR = 16000


def main() -> None:
    tone = harmonic_tone(880.0, 2.0, sample_rate=SR, amplitude=0.6)
    hiss = white_noise(2.0, sample_rate=SR, amplitude=0.5, seed=1)
    mixture, (tone_ref, hiss_ref) = make_mixture([tone, hiss])

    for query, reference in [("a clear tone", tone_ref), ("background hiss", hiss_ref)]:
        estimate = separate(mixture, query, sample_rate=SR)
        gain = si_sdr_improvement(estimate, mixture, reference)
        print(f"query={query!r:20s} SI-SDR improvement: {gain:5.2f} dB")


if __name__ == "__main__":
    main()
