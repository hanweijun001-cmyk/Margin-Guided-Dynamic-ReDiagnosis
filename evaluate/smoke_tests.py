"""Smoke tests for the phase-1 reproducible experiment scaffold.

Run with:
    python evaluate/smoke_tests.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_dataset_split_contract() -> None:
    from data.dataset import CWRUBearingDataset, create_splits

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        processed = root / "processed"
        splits = root / "splits"
        processed.mkdir()
        samples = np.arange(12 * 64, dtype=np.float32).reshape(12, 64)
        labels = np.array([0, 1, 2] * 4, dtype=np.int64)
        np.savez(processed / "cwru_windows.npz", samples=samples, labels=labels)

        split_paths = create_splits(
            processed_file=processed / "cwru_windows.npz",
            output_dir=splits,
            train_ratio=0.5,
            val_ratio=0.25,
            seed=7,
        )
        assert set(split_paths) == {"train", "validation", "test"}

        train = CWRUBearingDataset(processed / "cwru_windows.npz", splits / "train.csv")
        x, y = train[0]
        assert tuple(x.shape) == (1, 64)
        assert isinstance(y, int)
        assert len(train) == 6


def test_difficulty_scores_are_bounded() -> None:
    from models.difficulty import (
        prediction_uncertainty,
        signal_entropy,
        spectral_entropy,
    )

    signal = np.sin(np.linspace(0, 8 * np.pi, 128, dtype=np.float32))
    probabilities = np.array([[0.7, 0.2, 0.1]], dtype=np.float32)
    for score in (
        signal_entropy(signal),
        spectral_entropy(signal),
        prediction_uncertainty(probabilities),
    ):
        assert 0.0 <= score <= 1.0


def test_router_uses_threshold_config() -> None:
    from models.router import DifficultyAwareRouter

    router = DifficultyAwareRouter(threshold1=0.3, threshold2=0.7)
    assert router.select(0.1) == "cnn"
    assert router.select(0.5) == "resnet1d"
    assert router.select(0.9) == "transformer1d"


def test_models_forward_contract() -> None:
    try:
        import torch
    except ModuleNotFoundError:
        raise RuntimeError("SKIP: model forward contract requires PyTorch")

    from models.cnn import CNN1D
    from models.resnet1d import ResNet1D
    from models.transformer1d import Transformer1D

    x = torch.randn(2, 1, 128)
    for model_cls in (CNN1D, ResNet1D, Transformer1D):
        model = model_cls(num_classes=4)
        y = model(x)
        assert tuple(y.shape) == (2, 4)


def test_evaluation_artifacts_contract() -> None:
    from evaluate.metrics import classification_metrics, count_parameters

    y_true = np.array([0, 1, 1, 2])
    y_pred = np.array([0, 1, 2, 2])
    metrics = classification_metrics(y_true, y_pred)
    for key in ("accuracy", "precision", "recall", "f1"):
        assert key in metrics
        assert 0.0 <= metrics[key] <= 1.0

    class TinyModel:
        def parameters(self):
            return []

    assert count_parameters(TinyModel()) == 0
    json.dumps(metrics)


def main() -> None:
    tests = [
        test_dataset_split_contract,
        test_difficulty_scores_are_bounded,
        test_router_uses_threshold_config,
        test_models_forward_contract,
        test_evaluation_artifacts_contract,
    ]
    passed = 0
    skipped = 0
    for test in tests:
        try:
            test()
        except RuntimeError as exc:
            if str(exc).startswith("SKIP:"):
                skipped += 1
                print(str(exc))
                continue
            raise
        passed += 1
    print(f"smoke tests passed: {passed}; skipped: {skipped}")


if __name__ == "__main__":
    main()
