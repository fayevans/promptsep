from __future__ import annotations

import numpy as np

from promptsep.metrics import si_sdr


def test_perfect_estimate_scores_high() -> None:
    ref = np.random.default_rng(1).standard_normal(4096)
    assert si_sdr(ref, ref) > 100.0


def test_si_sdr_is_scale_invariant() -> None:
    rng = np.random.default_rng(2)
    ref = rng.standard_normal(4096)
    est = ref + 0.1 * rng.standard_normal(4096)
    assert np.isclose(si_sdr(est, ref), si_sdr(3.7 * est, ref))


def test_less_noise_scores_higher() -> None:
    rng = np.random.default_rng(3)
    ref = rng.standard_normal(4096)
    clean = ref + 0.01 * rng.standard_normal(4096)
    noisy = ref + 0.5 * rng.standard_normal(4096)
    assert si_sdr(clean, ref) > si_sdr(noisy, ref)
