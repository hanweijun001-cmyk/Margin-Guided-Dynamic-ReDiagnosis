"""Smoke tests for Adaptive Re-diagnosis voting utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_entropy_quantile_thresholds_use_validation_distribution() -> None:
    from evaluate.adaptive_rediagnosis import entropy_thresholds

    entropies = np.array([0.0, 1.0, 2.0, 3.0])
    thresholds = entropy_thresholds(entropies)
    assert thresholds["top25"] == np.quantile(entropies, 0.75)
    assert thresholds["top50"] == np.quantile(entropies, 0.50)
    assert thresholds["top75"] == np.quantile(entropies, 0.25)


def test_neighbor_indices_do_not_cross_source_file() -> None:
    from evaluate.adaptive_rediagnosis import neighbor_indices

    source_files = np.array(["a", "a", "b", "b"])
    assert neighbor_indices(0, source_files) == [0, 0, 1]
    assert neighbor_indices(1, source_files) == [0, 1, 1]
    assert neighbor_indices(2, source_files) == [2, 2, 3]


def test_adaptive_voting_rate_matches_entropy_mask() -> None:
    from evaluate.adaptive_rediagnosis import adaptive_predictions

    center_probs = np.array([[0.9, 0.1], [0.5, 0.5]], dtype=np.float32)
    voted_probs = np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float32)
    preds, mask = adaptive_predictions(center_probs, voted_probs, entropies=np.array([0.1, 0.9]), threshold=0.5)
    assert preds.tolist() == [0, 1]
    assert mask.tolist() == [False, True]
    assert mask.mean() == 0.5


def main() -> None:
    tests = [
        test_entropy_quantile_thresholds_use_validation_distribution,
        test_neighbor_indices_do_not_cross_source_file,
        test_adaptive_voting_rate_matches_entropy_mask,
    ]
    for test in tests:
        test()
    print(f"adaptive re-diagnosis smoke tests passed: {len(tests)}")


if __name__ == "__main__":
    main()
