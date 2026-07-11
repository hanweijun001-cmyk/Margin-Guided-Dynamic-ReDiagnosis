"""Metrics and efficiency utilities for fault diagnosis experiments."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Dict, Iterable, Mapping

import numpy as np


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    labels = np.unique(np.concatenate([y_true, y_pred]))
    accuracy = float(np.mean(y_true == y_pred)) if y_true.size else 0.0
    precisions = []
    recalls = []
    f1s = []
    for label in labels:
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    return {
        "accuracy": accuracy,
        "precision": float(np.mean(precisions)) if precisions else 0.0,
        "recall": float(np.mean(recalls)) if recalls else 0.0,
        "f1": float(np.mean(f1s)) if f1s else 0.0,
    }


def count_parameters(model: object) -> int:
    return int(sum(p.numel() for p in model.parameters() if getattr(p, "requires_grad", True)))


def estimate_flops(model: object, input_shape: tuple[int, ...]) -> int | None:
    try:
        import torch
        from thop import profile
    except ModuleNotFoundError:
        return None
    dummy = torch.randn(*input_shape)
    flops, _ = profile(model, inputs=(dummy,), verbose=False)
    return int(flops)


def measure_latency_ms(model: object, input_shape: tuple[int, ...], runs: int = 50, warmup: int = 5) -> float | None:
    try:
        import torch
    except ModuleNotFoundError:
        return None
    model.eval()
    dummy = torch.randn(*input_shape)
    with torch.no_grad():
        for _ in range(warmup):
            model(dummy)
        start = time.perf_counter()
        for _ in range(runs):
            model(dummy)
        elapsed = time.perf_counter() - start
    return float(elapsed * 1000.0 / runs)


def save_metrics_csv(rows: Iterable[Mapping[str, object]], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fieldnames = sorted({key for row in rows for key in row.keys()}) if rows else [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "params",
        "flops",
        "latency_ms",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def plot_pareto_curve(rows: Iterable[Mapping[str, object]], output_path: str | Path) -> Path:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("matplotlib is required to generate PNG plots. Install requirements.txt.") from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fig, ax = plt.subplots(figsize=(6, 4))
    if rows:
        x = [float(row.get("latency_ms", 0.0) or 0.0) for row in rows]
        y = [float(row.get("accuracy", 0.0) or 0.0) for row in rows]
        labels = [str(row.get("model", "")) for row in rows]
        ax.scatter(x, y)
        for label, xi, yi in zip(labels, x, y):
            ax.annotate(label, (xi, yi), textcoords="offset points", xytext=(5, 5))
    ax.set_xlabel("Inference latency (ms)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy-Latency Pareto Curve")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0
