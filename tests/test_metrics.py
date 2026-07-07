from __future__ import annotations

import numpy as np

from promptsep.metrics import sdr, sdr_improvement, si_sdr, si_sdr_improvement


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


def test_sdr_high_for_perfect_estimate() -> None:
    ref = np.random.default_rng(5).standard_normal(4096)
    assert sdr(ref, ref) > 100.0


def test_improvement_helpers_positive(
    tone_noise_mixture: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    mixture, tone_ref, _noise_ref = tone_noise_mixture
    # The clean reference is a perfect estimate, so both improvement metrics
    # must be strictly positive relative to the untouched mixture.
    assert si_sdr_improvement(tone_ref, mixture, tone_ref) > 0.0
    assert sdr_improvement(tone_ref, mixture, tone_ref) > 0.0
