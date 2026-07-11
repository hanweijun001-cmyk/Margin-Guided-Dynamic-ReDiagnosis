"""Difficulty scoring utilities."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, Mapping

import numpy as np


EPS = 1e-12


def signal_entropy(signal: np.ndarray, bins: int = 64) -> float:
    values = np.asarray(signal, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("signal must not be empty.")
    hist, _ = np.histogram(values, bins=bins, density=False)
    return _normalized_entropy(hist)


def spectral_entropy(signal: np.ndarray) -> float:
    values = np.asarray(signal, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("signal must not be empty.")
    power = np.abs(np.fft.rfft(values)) ** 2
    return _normalized_entropy(power)


def prediction_uncertainty(probabilities: np.ndarray) -> float:
    return prediction_entropy(probabilities)


def prediction_entropy(probabilities: np.ndarray) -> float:
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim == 2:
        probs = probs.mean(axis=0)
    if probs.size == 0:
        raise ValueError("probabilities must not be empty.")
    if np.any(probs < 0):
        raise ValueError("probabilities must be non-negative.")
    total = probs.sum()
    if total <= 0:
        raise ValueError("probabilities must sum to a positive value.")
    return _normalized_entropy(probs / total)


def combined_difficulty(
    signal: np.ndarray,
    probabilities: np.ndarray | None = None,
    weights: Mapping[str, float] | None = None,
) -> Dict[str, float]:
    weights = dict(weights or {"signal": 0.4, "spectral": 0.4, "uncertainty": 0.2})
    scores = {
        "signal_entropy": signal_entropy(signal),
        "spectral_entropy": spectral_entropy(signal),
    }
    if probabilities is not None:
        scores["prediction_uncertainty"] = prediction_uncertainty(probabilities)
    weighted_sum = (
        weights.get("signal", 0.0) * scores["signal_entropy"]
        + weights.get("spectral", 0.0) * scores["spectral_entropy"]
        + weights.get("uncertainty", 0.0) * scores.get("prediction_uncertainty", 0.0)
    )
    normalizer = (
        weights.get("signal", 0.0)
        + weights.get("spectral", 0.0)
        + (weights.get("uncertainty", 0.0) if probabilities is not None else 0.0)
    )
    scores["D"] = float(np.clip(weighted_sum / max(normalizer, EPS), 0.0, 1.0))
    return scores


def save_difficulty_scores(rows: Iterable[Mapping[str, object]], output_dir: str | Path) -> Dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    csv_path = output_dir / "difficulty_scores.csv"
    json_path = output_dir / "difficulty_scores.json"
    fieldnames = sorted({key for row in rows for key in row.keys()}) if rows else ["index", "D"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)
    return {"csv": csv_path, "json": json_path}


def _normalized_entropy(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[values > 0]
    if values.size <= 1:
        return 0.0
    probs = values / values.sum()
    entropy = -np.sum(probs * np.log(probs + EPS))
    max_entropy = np.log(values.size)
    return float(np.clip(entropy / max(max_entropy, EPS), 0.0, 1.0))
