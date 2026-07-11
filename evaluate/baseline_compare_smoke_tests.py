"""Smoke tests for fixed-expert baseline comparison helpers."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_confusion_matrix_shape_and_counts() -> None:
    from evaluate.baseline_compare import compute_confusion_matrix

    y_true = np.array([0, 0, 1, 1, 2])
    y_pred = np.array([0, 1, 1, 2, 2])
    matrix = compute_confusion_matrix(y_true, y_pred, num_classes=3)
    assert matrix.shape == (3, 3)
    assert matrix.sum() == len(y_true)
    assert matrix[0, 0] == 1
    assert matrix[1, 2] == 1


def test_comparison_markdown_mentions_both_models() -> None:
    from evaluate.baseline_compare import write_comparison

    rows = [
        {"model": "cnn", "test": {"accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5}, "latency_ms": 1.0, "params": 10, "flops": 100},
        {"model": "transformer1d", "test": {"accuracy": 0.6, "precision": 0.6, "recall": 0.6, "f1": 0.6}, "latency_ms": 2.0, "params": 20, "flops": 200},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "comparison.md"
        write_comparison(rows, path)
        text = path.read_text(encoding="utf-8")
    assert "cnn" in text
    assert "transformer1d" in text
    assert "Dynamic Router was not run" in text


def main() -> None:
    tests = [test_confusion_matrix_shape_and_counts, test_comparison_markdown_mentions_both_models]
    for test in tests:
        test()
    print(f"baseline compare smoke tests passed: {len(tests)}")


if __name__ == "__main__":
    main()
