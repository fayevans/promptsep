"""A tiny reproducible benchmark on synthetic two-source mixtures.

For each trial we mix a tonal source with a noise source, ask promptsep to
recover each one, and report the SI-SDR improvement over the raw mixture.

Run with::

    python examples/evaluate_synthetic.py
"""

from __future__ import annotations

from statistics import mean

from promptsep import separate, si_sdr_improvement
from promptsep.synth import harmonic_tone, make_mixture, white_noise

SR = 16000

TRIALS = [
    (220.0, "a low steady tone", "background hiss"),
    (880.0, "a clear tone", "static noise"),
    (2000.0, "a high tone", "hiss"),
]


def main() -> None:
    tone_gains = []
    noise_gains = []
    for freq, tone_query, noise_query in TRIALS:
        tone = harmonic_tone(freq, 2.0, sample_rate=SR, amplitude=0.6)
        noise = white_noise(2.0, sample_rate=SR, amplitude=0.5, seed=int(freq))
        mixture, (tone_ref, noise_ref) = make_mixture([tone, noise])

        tone_est = separate(mixture, tone_query, sample_rate=SR)
        noise_est = separate(mixture, noise_query, sample_rate=SR)
        t_gain = si_sdr_improvement(tone_est, mixture, tone_ref)
        n_gain = si_sdr_improvement(noise_est, mixture, noise_ref)
        tone_gains.append(t_gain)
        noise_gains.append(n_gain)
        print(f"{freq:6.0f} Hz | tone +{t_gain:5.2f} dB | noise +{n_gain:5.2f} dB")

    print("-" * 40)
    print(f"mean tone improvement:  {mean(tone_gains):5.2f} dB")
    print(f"mean noise improvement: {mean(noise_gains):5.2f} dB")


if __name__ == "__main__":
    main()
