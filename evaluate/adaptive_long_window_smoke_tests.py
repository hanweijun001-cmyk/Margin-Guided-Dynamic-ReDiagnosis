"""Smoke tests for Adaptive Long-Window Re-diagnosis utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_adaptive_long_predictions_switch_on_entropy() -> None:
    from evaluate.adaptive_long_window import adaptive_long_predictions

    short_probs = np.array([[0.9, 0.1], [0.55, 0.45]], dtype=np.float32)
    long_probs = np.array([[0.2, 0.8], [0.1, 0.9]], dtype=np.float32)
    preds, mask = adaptive_long_predictions(short_probs, long_probs, entropies=np.array([0.1, 0.9]), threshold=0.5)
    assert preds.tolist() == [0, 1]
    assert mask.tolist() == [False, True]


def test_long_window_rows_include_usage_and_flops() -> None:
    from evaluate.adaptive_long_window import strategy_row

    row = strategy_row(
        "x",
        y_true=np.array([0, 1]),
        y_pred=np.array([0, 1]),
        latency_ms=2.0,
        long_usage_rate=0.5,
        short_flops=10,
        long_flops=30,
    )
    assert row["long_window_usage_rate"] == 0.5
    assert row["flops"] == 25
    assert row["accuracy"] == 1.0


def test_align_short_to_long_uses_nearest_center_same_source() -> None:
    from evaluate.adaptive_long_window import align_short_to_long_indices

    aligned = align_short_to_long_indices(
        long_indices=np.array([0, 1]),
        long_sources=np.array(["a", "b"]),
        long_starts=np.array([0, 2048]),
        short_sources=np.array(["a", "a", "b", "b"]),
        short_starts=np.array([0, 1024, 1536, 2560]),
        short_window=1024,
        long_window=2048,
    )
    assert aligned.tolist() == [0, 3]


def main() -> None:
    tests = [
        test_adaptive_long_predictions_switch_on_entropy,
        test_long_window_rows_include_usage_and_flops,
        test_align_short_to_long_uses_nearest_center_same_source,
    ]
    for test in tests:
        test()
    print(f"adaptive long-window smoke tests passed: {len(tests)}")


if __name__ == "__main__":
    main()
