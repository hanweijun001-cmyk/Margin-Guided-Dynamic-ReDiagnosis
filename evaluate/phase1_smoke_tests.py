"""Phase-1 smoke tests for two-expert dynamic diagnosis."""

from __future__ import annotations

import tempfile
from pathlib import Path
import sys
import json

import numpy as np
from scipy.io import savemat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_prediction_entropy_is_normalized() -> None:
    from models.difficulty import prediction_entropy

    confident = prediction_entropy(np.array([[0.98, 0.01, 0.01]], dtype=np.float32))
    uncertain = prediction_entropy(np.array([[1 / 3, 1 / 3, 1 / 3]], dtype=np.float32))
    assert 0.0 <= confident <= 1.0
    assert 0.0 <= uncertain <= 1.0
    assert confident < uncertain


def test_two_expert_router_uses_single_threshold() -> None:
    from models.router import TwoExpertRouter

    router = TwoExpertRouter(threshold=0.5)
    assert router.select(0.1) == "cnn"
    assert router.select(0.5) == "transformer1d"
    assert router.select(0.9) == "transformer1d"


def test_cwru_preprocessor_creates_windows_and_splits() -> None:
    from data.preprocess_cwru import preprocess_cwru

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw = root / "raw"
        raw.mkdir()
        signal_a = np.sin(np.linspace(0, 10, 128, dtype=np.float32)).reshape(-1, 1)
        signal_b = np.cos(np.linspace(0, 10, 128, dtype=np.float32)).reshape(-1, 1)
        savemat(raw / "097.mat", {"X097_DE_time": signal_a})
        savemat(raw / "105.mat", {"X105_DE_time": signal_b})

        result = preprocess_cwru(
            raw_dir=raw,
            processed_file=root / "processed" / "cwru_windows.npz",
            splits_dir=root / "splits",
            window_size=32,
            stride=16,
            seed=3,
        )
        with np.load(result["processed_file"]) as data:
            assert data["samples"].shape[1] == 32
            assert set(np.unique(data["labels"]).tolist()) == {0, 1}
        assert (root / "splits" / "train.csv").exists()
        assert (root / "splits" / "validation.csv").exists()
        assert (root / "splits" / "test.csv").exists()


def test_cwru_preprocessor_labels_fault_type_not_file_stem() -> None:
    from data.preprocess_cwru import preprocess_cwru

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw = root / "raw"
        (raw / "Ball").mkdir(parents=True)
        savemat(raw / "Ball" / "B007.mat", {"X001_DE_time": np.arange(96, dtype=np.float32).reshape(-1, 1)})
        savemat(raw / "Ball" / "B014.mat", {"X002_DE_time": np.arange(96, dtype=np.float32).reshape(-1, 1)})

        preprocess_cwru(
            raw_dir=raw,
            processed_file=root / "processed" / "cwru_windows.npz",
            splits_dir=root / "splits",
            window_size=32,
            stride=32,
        )
        mapping = json.loads((root / "processed" / "class_mapping.json").read_text(encoding="utf-8"))
        with np.load(root / "processed" / "cwru_windows.npz") as data:
            labels = set(np.unique(data["labels"]).tolist())
        assert mapping == {"Ball": 0}
        assert labels == {0}


def test_cwru_preprocessor_respects_file_level_splits() -> None:
    from data.preprocess_cwru import preprocess_cwru

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw = root / "raw"
        splits = root / "splits"
        (raw / "A").mkdir(parents=True)
        (raw / "B").mkdir(parents=True)
        splits.mkdir()
        savemat(raw / "A" / "a.mat", {"X001_DE_time": np.arange(96, dtype=np.float32).reshape(-1, 1)})
        savemat(raw / "B" / "b.mat", {"X002_DE_time": np.arange(96, dtype=np.float32).reshape(-1, 1)})
        (splits / "train_files.csv").write_text("relative_path,category,file_name\nA/a.mat,A,a.mat\n", encoding="utf-8")
        (splits / "validation_files.csv").write_text("relative_path,category,file_name\nB/b.mat,B,b.mat\n", encoding="utf-8")
        (splits / "test_files.csv").write_text("relative_path,category,file_name\nB/b.mat,B,b.mat\n", encoding="utf-8")

        preprocess_cwru(
            raw_dir=raw,
            processed_file=root / "processed" / "cwru_windows.npz",
            splits_dir=splits,
            window_size=32,
            stride=32,
        )
        train_csv = (splits / "train.csv").read_text(encoding="utf-8")
        validation_csv = (splits / "validation.csv").read_text(encoding="utf-8")
        assert "B/b.mat" not in train_csv
        assert "B/b.mat" in validation_csv


def test_dynamic_predictions_route_high_entropy_to_transformer() -> None:
    from evaluate.phase1_experiment import dynamic_predictions_from_probabilities

    cnn_probs = np.array([[0.99, 0.01], [0.5, 0.5]], dtype=np.float32)
    transformer_probs = np.array([[0.2, 0.8], [0.1, 0.9]], dtype=np.float32)
    preds, route_mask, difficulties = dynamic_predictions_from_probabilities(
        cnn_probs=cnn_probs,
        transformer_probs=transformer_probs,
        threshold=0.5,
    )
    assert preds.tolist() == [0, 1]
    assert route_mask.tolist() == [False, True]
    assert difficulties[0] < difficulties[1]


def main() -> None:
    tests = [
        test_prediction_entropy_is_normalized,
        test_two_expert_router_uses_single_threshold,
        test_cwru_preprocessor_creates_windows_and_splits,
        test_cwru_preprocessor_labels_fault_type_not_file_stem,
        test_cwru_preprocessor_respects_file_level_splits,
        test_dynamic_predictions_route_high_entropy_to_transformer,
    ]
    for test in tests:
        test()
    print(f"phase1 smoke tests passed: {len(tests)}")


if __name__ == "__main__":
    main()
