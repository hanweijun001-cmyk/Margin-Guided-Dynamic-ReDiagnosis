"""CWRU `.mat` preprocessing into windowed NPZ data."""

from __future__ import annotations

import json
from pathlib import Path
import csv
import sys
from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy.io import loadmat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import create_splits

NORMAL_SOURCE_FILE = "Normal/Normal_0.mat"


def preprocess_cwru(
    raw_dir: str | Path = "data/raw",
    processed_file: str | Path = "data/processed/cwru_windows.npz",
    splits_dir: str | Path = "data/splits",
    window_size: int = 1024,
    stride: int = 512,
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> Dict[str, str]:
    raw_dir = Path(raw_dir)
    processed_file = Path(processed_file)
    splits_dir = Path(splits_dir)
    mat_files = sorted(raw_dir.rglob("*.mat"))
    if not mat_files:
        raise FileNotFoundError(f"No CWRU .mat files found under {raw_dir}. Upload official CWRU files first.")
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size and stride must be positive.")

    samples = []
    labels = []
    source_files = []
    window_starts = []
    class_names = sorted({_class_name_for(path, raw_dir) for path in mat_files})
    class_to_label = {name: idx for idx, name in enumerate(class_names)}
    for path in mat_files:
        signal_name, signal = _load_signal(path)
        relative_path = path.relative_to(raw_dir).as_posix()
        class_name = _class_name_for(path, raw_dir)
        for start, window in _window_signal(signal, window_size, stride):
            samples.append(window)
            labels.append(class_to_label[class_name])
            source_files.append(relative_path)
            window_starts.append(start)

    if not samples:
        raise ValueError("No windows were created. Check window_size/stride and raw signal lengths.")

    processed_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        processed_file,
        samples=np.asarray(samples, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        class_names=np.asarray(class_names),
        source_files=np.asarray(source_files),
        window_starts=np.asarray(window_starts, dtype=np.int64),
        window_size=np.asarray(window_size),
        stride=np.asarray(stride),
    )
    mapping_path = processed_file.parent / "class_mapping.json"
    mapping_path.write_text(json.dumps(class_to_label, indent=2), encoding="utf-8")
    if _has_file_level_splits(splits_dir):
        split_paths = _create_window_splits_from_files(
            source_files=source_files,
            labels=labels,
            splits_dir=splits_dir,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )
        split_policy = "fault files split at raw-file level; Normal_0 windows split by ratio because only one normal raw file exists"
    else:
        split_paths = create_splits(processed_file, splits_dir, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed)
        split_policy = "random window split fallback; use only when raw-file leakage is not a concern"
    readme_path = processed_file.parent / "README.md"
    readme_path.write_text(
        "\n".join(
            [
                "# Processed CWRU Data",
                "",
                f"- Source directory: `{raw_dir}`",
                f"- Processed file: `{processed_file}`",
                f"- Window size: {window_size}",
                f"- Stride: {stride}",
                f"- Classes are assigned by category directory name; flat files fall back to `.mat` file stem.",
                f"- Split policy: {split_policy}",
                f"- Requested ratios for fallback split: train={train_ratio}, validation={val_ratio}, test={1 - train_ratio - val_ratio}",
                f"- Random seed: {seed}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {
        "processed_file": str(processed_file),
        "class_mapping": str(mapping_path),
        "readme": str(readme_path),
        "train_split": str(split_paths["train"]),
        "validation_split": str(split_paths["validation"]),
        "test_split": str(split_paths["test"]),
    }


def write_split_strategy(splits_dir: str | Path = "data/splits") -> Path:
    splits_dir = Path(splits_dir)
    path = splits_dir.parent / "splits_strategy.md"
    path.write_text(
        "\n".join(
            [
                "# Split Strategy",
                "",
                "Phase 1 uses a hybrid leakage-control policy:",
                "",
                "- Fault classes remain leakage-free at the raw-file level.",
                "- `Normal/Normal_0.mat` is the only normal raw file in the requested minimal subset, so its windows are split across train/validation/test.",
                "- This exception is recorded explicitly and should not be applied to fault files.",
                "- Window-level files `train.csv`, `validation.csv`, and `test.csv` include a `source_file` column.",
                "",
                "Fault raw-file split:",
                "",
                "- Train: `InnerRace/IR007.mat`, `Ball/B007.mat`, `OuterRace/OR007.mat`",
                "- Validation: `InnerRace/IR014.mat`, `Ball/B014.mat`, `OuterRace/OR014.mat`",
                "- Test: `InnerRace/IR021.mat`, `Ball/B021.mat`, `OuterRace/OR021.mat`",
                "",
                "Normal window split:",
                "",
                "- `Normal/Normal_0.mat` windows are deterministically shuffled with the configured seed.",
                "- Default ratios: train 70%, validation 15%, test 15%.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


def _load_signal(path: Path) -> Tuple[str, np.ndarray]:
    mat = loadmat(path)
    candidates = []
    for key, value in mat.items():
        if key.startswith("__"):
            continue
        arr = np.asarray(value).squeeze()
        if arr.ndim == 1 and np.issubdtype(arr.dtype, np.number) and arr.size > 1:
            candidates.append((key, arr.astype(np.float32)))
    if not candidates:
        raise ValueError(f"No 1D numeric vibration signal found in {path}.")
    candidates.sort(key=lambda item: (not item[0].endswith("_DE_time"), -item[1].size))
    return candidates[0]


def _class_name_for(path: Path, raw_dir: Path) -> str:
    parent = path.parent
    return path.stem if parent == raw_dir else parent.name


def _window_signal(signal: np.ndarray, window_size: int, stride: int) -> Iterable[Tuple[int, np.ndarray]]:
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    for start in range(0, signal.size - window_size + 1, stride):
        window = signal[start : start + window_size]
        std = float(window.std())
        if std > 0:
            window = (window - float(window.mean())) / std
        yield start, window


def _has_file_level_splits(splits_dir: Path) -> bool:
    return all((splits_dir / f"{split}_files.csv").exists() for split in ("train", "validation", "test"))


def _create_window_splits_from_files(
    source_files: List[str],
    labels: List[int],
    splits_dir: Path,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Dict[str, Path]:
    paths = {}
    normal_split_indices = _split_normal_indices(source_files, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed)
    for split in ("train", "validation", "test"):
        allowed = _read_file_split(splits_dir / f"{split}_files.csv")
        indices = [
            idx
            for idx, source_file in enumerate(source_files)
            if source_file in allowed or idx in normal_split_indices[split]
        ]
        if not indices:
            raise ValueError(f"No windows matched {split}_files.csv. Check relative paths.")
        path = splits_dir / f"{split}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["index", "label", "source_file"])
            writer.writeheader()
            for idx in indices:
                writer.writerow({"index": idx, "label": int(labels[idx]), "source_file": source_files[idx]})
        paths[split] = path
    write_split_strategy(splits_dir)
    return paths


def _split_normal_indices(source_files: List[str], train_ratio: float, val_ratio: float, seed: int) -> Dict[str, set[int]]:
    normal_indices = [idx for idx, source_file in enumerate(source_files) if source_file == NORMAL_SOURCE_FILE]
    if not normal_indices:
        return {"train": set(), "validation": set(), "test": set()}
    rng = np.random.default_rng(seed)
    shuffled = np.asarray(normal_indices, dtype=np.int64)
    rng.shuffle(shuffled)
    train_end = int(len(shuffled) * train_ratio)
    val_end = train_end + int(len(shuffled) * val_ratio)
    return {
        "train": set(shuffled[:train_end].tolist()),
        "validation": set(shuffled[train_end:val_end].tolist()),
        "test": set(shuffled[val_end:].tolist()),
    }


def _read_file_split(path: Path) -> set[str]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if "relative_path" not in (reader.fieldnames or []):
            raise KeyError(f"{path} must contain a relative_path column.")
        return {row["relative_path"].replace("\\", "/") for row in reader}


if __name__ == "__main__":
    result = preprocess_cwru()
    print(json.dumps(result, indent=2))
