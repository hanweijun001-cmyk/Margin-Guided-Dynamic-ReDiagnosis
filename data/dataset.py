"""CWRU bearing dataset loader and deterministic split utilities."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class SplitConfig:
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    seed: int = 42


class CWRUBearingDataset:
    """Load preprocessed CWRU windows from an NPZ file plus a split CSV.

    Expected NPZ keys:
        samples: array shaped [N, L] or [N, C, L]
        labels: integer array shaped [N]
    Expected split CSV columns:
        index,label
    """

    def __init__(self, processed_file: str | Path, split_file: str | Path):
        self.processed_file = Path(processed_file)
        self.split_file = Path(split_file)
        if not self.processed_file.exists():
            raise FileNotFoundError(f"Processed dataset not found: {self.processed_file}")
        if not self.split_file.exists():
            raise FileNotFoundError(f"Split file not found: {self.split_file}")

        with np.load(self.processed_file) as data:
            if "samples" not in data or "labels" not in data:
                raise KeyError("Processed NPZ must contain 'samples' and 'labels'.")
            self.samples = data["samples"].astype(np.float32)
            self.labels = data["labels"].astype(np.int64)
        self.indices = _read_split_indices(self.split_file)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Tuple[np.ndarray, int]:
        idx = self.indices[item]
        sample = self.samples[idx]
        if sample.ndim == 1:
            sample = sample[None, :]
        return sample.astype(np.float32), int(self.labels[idx])


def create_splits(
    processed_file: str | Path,
    output_dir: str | Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Path]:
    """Create train/validation/test CSV files from a processed CWRU NPZ."""

    processed_file = Path(processed_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(processed_file) as data:
        labels = data["labels"].astype(np.int64)
    n_samples = len(labels)
    if n_samples == 0:
        raise ValueError("Cannot split an empty dataset.")
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio must be in (0, 1).")
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError("val_ratio must be in [0, 1).")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be < 1.")

    rng = np.random.default_rng(seed)
    indices = np.arange(n_samples)
    rng.shuffle(indices)

    train_end = int(n_samples * train_ratio)
    val_end = train_end + int(n_samples * val_ratio)
    splits = {
        "train": indices[:train_end],
        "validation": indices[train_end:val_end],
        "test": indices[val_end:],
    }

    paths: Dict[str, Path] = {}
    for name, split_indices in splits.items():
        path = output_dir / f"{name}.csv"
        _write_split(path, split_indices.tolist(), labels)
        paths[name] = path
    return paths


def inspect_data_dir(data_root: str | Path = "data") -> Dict[str, object]:
    """Return a non-destructive status summary for the data directory."""

    root = Path(data_root)
    expected = ["raw", "processed", "splits"]
    status = {
        "root": str(root),
        "exists": root.exists(),
        "subdirectories": {},
        "raw_files": [],
        "processed_files": [],
        "split_files": [],
    }
    for subdir in expected:
        path = root / subdir
        files = sorted(p.name for p in path.iterdir() if p.is_file()) if path.exists() else []
        status["subdirectories"][subdir] = {"exists": path.exists(), "file_count": len(files)}
        status[f"{subdir}_files"] = files
    return status


def _read_split_indices(split_file: Path) -> List[int]:
    with split_file.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if "index" not in (reader.fieldnames or []):
            raise KeyError("Split CSV must contain an 'index' column.")
        return [int(row["index"]) for row in reader]


def _write_split(path: Path, indices: List[int], labels: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["index", "label"])
        writer.writeheader()
        for idx in indices:
            writer.writerow({"index": idx, "label": int(labels[idx])})
