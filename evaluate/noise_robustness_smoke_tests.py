"""Smoke tests for noise robustness pilot utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_add_gaussian_noise_reaches_target_snr() -> None:
    from evaluate.noise_robustness import add_gaussian_noise_snr, estimate_snr_db

    rng = np.random.default_rng(0)
    signal = np.ones((8, 128), dtype=np.float32)
    noisy = add_gaussian_noise_snr(signal, 4.0, rng)
    snr = estimate_snr_db(signal, noisy - signal)
    assert abs(snr - 4.0) < 0.5


def test_clean_noise_level_is_identity() -> None:
    from evaluate.noise_robustness import noisy_samples_for_snr

    samples = np.arange(12, dtype=np.float32).reshape(3, 4)
    out = noisy_samples_for_snr(samples, None, seed=0)
    assert np.array_equal(samples, out)


def test_random_mask_preserves_voting_count() -> None:
    from evaluate.noise_robustness import random_mask_like

    mask = np.array([True, False, True, False, False])
    random_mask = random_mask_like(mask, seed=1)
    assert random_mask.sum() == mask.sum()


def main() -> None:
    tests = [
        test_add_gaussian_noise_reaches_target_snr,
        test_clean_noise_level_is_identity,
        test_random_mask_preserves_voting_count,
    ]
    for test in tests:
        test()
    print(f"noise robustness smoke tests passed: {len(tests)}")


if __name__ == "__main__":
    main()
