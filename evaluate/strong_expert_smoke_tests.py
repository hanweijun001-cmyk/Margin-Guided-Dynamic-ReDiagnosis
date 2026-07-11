"""Smoke tests for strong expert candidate models and reporting helpers."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_candidate_model_forward_contracts() -> None:
    import torch

    from models.se_cnn import SECNN1D
    from models.tcn import TCN1D

    x = torch.randn(2, 1, 128)
    for model_cls in (TCN1D, SECNN1D):
        model = model_cls(num_classes=4)
        y = model(x)
        assert tuple(y.shape) == (2, 4)


def test_strong_expert_comparison_mentions_no_dynamic() -> None:
    from evaluate.strong_expert_search import write_strong_comparison

    rows = [
        {"model": "cnn", "best_validation_accuracy": 0.6, "test": {"accuracy": 0.7, "precision": 0.7, "recall": 0.7, "f1": 0.7}, "latency_ms": 1, "params": 10, "flops": 100},
        {"model": "resnet1d", "best_validation_accuracy": 0.7, "test": {"accuracy": 0.8, "precision": 0.8, "recall": 0.8, "f1": 0.8}, "latency_ms": 2, "params": 20, "flops": 200},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "comparison.md"
        write_strong_comparison(rows, path)
        text = path.read_text(encoding="utf-8")
    assert "Dynamic Router was not run" in text
    assert "resnet1d" in text
    assert "strong expert" in text


def main() -> None:
    tests = [test_candidate_model_forward_contracts, test_strong_expert_comparison_mentions_no_dynamic]
    for test in tests:
        test()
    print(f"strong expert smoke tests passed: {len(tests)}")


if __name__ == "__main__":
    main()
