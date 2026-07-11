"""Adaptive Long-Window Re-diagnosis Pilot."""

from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import CWRUBearingDataset
from data.preprocess_cwru import preprocess_cwru
from evaluate.adaptive_rediagnosis import entropy_thresholds, random_mask_like
from evaluate.baseline_compare import train_and_evaluate_baseline
from evaluate.metrics import classification_metrics, estimate_flops
from models.cnn import CNN1D
from models.difficulty import prediction_entropy


def adaptive_long_predictions(short_probs: np.ndarray, long_probs: np.ndarray, entropies: np.ndarray, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    mask = np.asarray(entropies) >= threshold
    preds = np.where(mask, np.argmax(long_probs, axis=1), np.argmax(short_probs, axis=1))
    return preds.astype(np.int64), mask.astype(bool)


def run_adaptive_long_window(output_dir: str | Path = "results/adaptive_long_window") -> Dict[str, object]:
    import torch
    from torch.utils.data import DataLoader

    output_dir = Path(output_dir)
    _reset_output_dir(output_dir)
    short_processed = Path("data/processed/cwru_windows.npz")
    long_processed = Path("data/processed/cwru_windows_2048.npz")
    long_splits = Path("data/splits_2048")
    preprocess_cwru(
        raw_dir="data/raw",
        processed_file=short_processed,
        splits_dir="data/splits",
        window_size=1024,
        stride=512,
        seed=42,
        train_ratio=0.70,
        val_ratio=0.15,
    )
    shutil.copytree("data/splits", long_splits, dirs_exist_ok=True)
    preprocess_cwru(
        raw_dir="data/raw",
        processed_file=long_processed,
        splits_dir=long_splits,
        window_size=2048,
        stride=1024,
        seed=42,
        train_ratio=0.70,
        val_ratio=0.15,
    )

    with np.load(short_processed) as short_data:
        short_samples = short_data["samples"].astype(np.float32)
        short_labels = short_data["labels"].astype(np.int64)
        short_sources = short_data["source_files"].astype(str)
        short_starts = short_data["window_starts"].astype(np.int64)
        short_classes = [str(item) for item in short_data["class_names"].tolist()]
    with np.load(long_processed) as long_data:
        long_samples = long_data["samples"].astype(np.float32)
        long_labels = long_data["labels"].astype(np.int64)
        long_sources = long_data["source_files"].astype(str)
        long_starts = long_data["window_starts"].astype(np.int64)
        long_classes = [str(item) for item in long_data["class_names"].tolist()]
    if short_classes != long_classes:
        raise ValueError("Short and long processed data have different class mappings.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Train fixed CNN-2048 long-window model.
    long_train = DataLoader(CWRUBearingDataset(long_processed, long_splits / "train.csv"), batch_size=64, shuffle=True)
    long_val = DataLoader(CWRUBearingDataset(long_processed, long_splits / "validation.csv"), batch_size=64)
    long_test = DataLoader(CWRUBearingDataset(long_processed, long_splits / "test.csv"), batch_size=64)
    long_model = CNN1D(num_classes=len(long_classes)).to(device)
    (output_dir / "cnn_2048").mkdir(parents=True, exist_ok=True)
    long_result = train_and_evaluate_baseline(
        name="cnn_2048",
        model=long_model,
        train_loader=long_train,
        val_loader=long_val,
        test_loader=long_test,
        device=device,
        epochs=50,
        learning_rate=0.001,
        input_length=2048,
        class_names=long_classes,
        output_dir=output_dir / "cnn_2048",
    )
    (output_dir / "cnn_2048_metrics.json").write_text(json.dumps(long_result, indent=2), encoding="utf-8")

    short_model = CNN1D(num_classes=len(short_classes)).to(device)
    short_checkpoint = torch.load("results/baseline_compare/cnn/best_checkpoint.pt", map_location=device)
    short_model.load_state_dict(short_checkpoint["model_state_dict"])
    short_model.eval()
    long_model.eval()

    long_val_indices = read_indices(long_splits / "validation.csv")
    long_test_indices = read_indices(long_splits / "test.csv")
    short_val_indices = align_short_to_long_indices(long_val_indices, long_sources, long_starts, short_sources, short_starts, short_window=1024, long_window=2048)
    short_test_indices = align_short_to_long_indices(long_test_indices, long_sources, long_starts, short_sources, short_starts, short_window=1024, long_window=2048)
    short_val_probs, short_latency = predict_indices(short_model, short_samples, short_val_indices, device)
    short_test_probs, short_test_latency = predict_indices(short_model, short_samples, short_test_indices, device)
    long_test_probs, long_test_latency = predict_indices(long_model, long_samples, long_test_indices, device)
    val_entropies = np.asarray([prediction_entropy(row) for row in short_val_probs])
    test_entropies = np.asarray([prediction_entropy(row) for row in short_test_probs])
    thresholds = entropy_thresholds(val_entropies)

    y_true = long_labels[long_test_indices]

    short_flops = estimate_flops(short_model, (1, 1, 1024))
    long_flops = estimate_flops(long_model, (1, 1, 2048))
    rows = []
    rows.append(strategy_row("cnn_1024_single", y_true, np.argmax(short_test_probs, axis=1), short_test_latency, 0.0, short_flops, long_flops))
    rows.append(strategy_row("cnn_2048_all", y_true, np.argmax(long_test_probs, axis=1), long_test_latency, 1.0, short_flops, long_flops))
    for name, threshold in thresholds.items():
        pred, mask = adaptive_long_predictions(short_test_probs, long_test_probs, test_entropies, threshold)
        usage = float(mask.mean())
        rows.append(strategy_row(f"adaptive_{name}", y_true, pred, mixed_latency(short_test_latency, long_test_latency, usage), usage, short_flops, long_flops))
        random_rows = []
        for seed in (0, 1, 2):
            random_mask = random_mask_like(mask, seed)
            random_pred = np.where(random_mask, np.argmax(long_test_probs, axis=1), np.argmax(short_test_probs, axis=1))
            random_rows.append(
                strategy_row(
                    f"random_{name}_seed{seed}",
                    y_true,
                    random_pred,
                    mixed_latency(short_test_latency, long_test_latency, float(random_mask.mean())),
                    float(random_mask.mean()),
                    short_flops,
                    long_flops,
                )
            )
        rows.extend(random_rows)
        rows.append(mean_std_random_row(name, random_rows))

    write_outputs(rows, thresholds, val_entropies, test_entropies, output_dir)
    return {"output_dir": str(output_dir), "long_result": long_result, "thresholds": thresholds, "rows": rows}


def read_indices(path: Path) -> np.ndarray:
    return np.asarray([int(row["index"]) for row in csv.DictReader(path.open(newline="", encoding="utf-8"))], dtype=np.int64)


def align_short_to_long_indices(
    long_indices: np.ndarray,
    long_sources: np.ndarray,
    long_starts: np.ndarray,
    short_sources: np.ndarray,
    short_starts: np.ndarray,
    short_window: int,
    long_window: int,
) -> np.ndarray:
    by_source: Dict[str, np.ndarray] = {}
    for source in np.unique(short_sources):
        by_source[str(source)] = np.where(short_sources == source)[0]
    aligned = []
    for long_idx in long_indices:
        source = str(long_sources[long_idx])
        candidates = by_source[source]
        long_center = int(long_starts[long_idx]) + long_window / 2.0
        short_centers = short_starts[candidates] + short_window / 2.0
        aligned.append(int(candidates[int(np.argmin(np.abs(short_centers - long_center)))]))
    return np.asarray(aligned, dtype=np.int64)


def predict_indices(model, samples: np.ndarray, indices: np.ndarray, device, batch_size: int = 128) -> Tuple[np.ndarray, float]:
    import torch

    probs = []
    elapsed = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            x = torch.from_numpy(samples[batch_indices][:, None, :]).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed += time.perf_counter() - t0
            count += int(x.shape[0])
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0), float(elapsed * 1000.0 / max(count, 1))


def mixed_latency(short_latency: float, long_latency: float, long_usage_rate: float) -> float:
    return float((1.0 - long_usage_rate) * short_latency + long_usage_rate * (short_latency + long_latency))


def strategy_row(name: str, y_true: np.ndarray, y_pred: np.ndarray, latency_ms: float, long_usage_rate: float, short_flops: int | None, long_flops: int | None) -> Dict[str, object]:
    metrics = classification_metrics(y_true, y_pred)
    if short_flops is None or long_flops is None:
        flops = None
    else:
        flops = int((1.0 - long_usage_rate) * short_flops + long_usage_rate * (short_flops + long_flops))
    return {
        "strategy": name,
        **metrics,
        "latency_ms": float(latency_ms),
        "flops": flops,
        "long_window_usage_rate": float(long_usage_rate),
    }


def mean_std_random_row(name: str, random_rows: List[Dict[str, object]]) -> Dict[str, object]:
    row: Dict[str, object] = {"strategy": f"random_{name}_mean_std"}
    for field in ("accuracy", "precision", "recall", "f1", "latency_ms", "flops", "long_window_usage_rate"):
        values = np.asarray([float(item[field]) for item in random_rows])
        row[f"{field}_mean"] = float(values.mean())
        row[f"{field}_std"] = float(values.std(ddof=0))
    return row


def write_outputs(rows, thresholds, val_entropies, test_entropies, output_dir: Path) -> None:
    (output_dir / "metrics.json").write_text(json.dumps({"thresholds": thresholds, "rows": rows}, indent=2), encoding="utf-8")
    write_metrics_csv(rows, output_dir / "metrics.csv")
    plot_accuracy_latency(rows, output_dir / "accuracy_latency_plot.png")
    plot_entropy_distribution(val_entropies, test_entropies, thresholds, output_dir / "entropy_distribution.png")
    plot_threshold_metric(rows, "accuracy", output_dir / "threshold_vs_accuracy.png")
    plot_threshold_metric(rows, "flops", output_dir / "threshold_vs_flops.png")
    (output_dir / "comparison.md").write_text(comparison_md(rows, thresholds), encoding="utf-8")


def write_metrics_csv(rows, path: Path) -> None:
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_accuracy_latency(rows, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for row in rows:
        if "accuracy" not in row or str(row["strategy"]).startswith("random_"):
            continue
        ax.scatter(float(row["latency_ms"]), float(row["accuracy"]))
        ax.annotate(row["strategy"], (float(row["latency_ms"]), float(row["accuracy"])), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Latency estimate per sample (ms)")
    ax.set_ylabel("Accuracy")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_entropy_distribution(val_entropies, test_entropies, thresholds, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(val_entropies, bins=30, alpha=0.55, label="validation")
    ax.hist(test_entropies, bins=30, alpha=0.55, label="test")
    for name, threshold in thresholds.items():
        ax.axvline(threshold, linestyle="--", label=name)
    ax.set_xlabel("CNN-1024 prediction entropy")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_threshold_metric(rows, metric: str, path: Path) -> None:
    selected = [row for row in rows if str(row["strategy"]).startswith("adaptive_")]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([row["strategy"].replace("adaptive_", "") for row in selected], [float(row[metric]) for row in selected], marker="o")
    ax.set_xlabel("Entropy threshold policy")
    ax.set_ylabel(metric)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def comparison_md(rows: List[Dict[str, object]], thresholds: Dict[str, float]) -> str:
    by_name = {row["strategy"]: row for row in rows}
    short = by_name["cnn_1024_single"]
    long = by_name["cnn_2048_all"]
    lines = [
        "# Adaptive Long-Window Re-diagnosis Pilot",
        "",
        "Dynamic Router was not run. Transformer/ResNet/TCN/SE-CNN were not trained.",
        "",
        "## Validation Entropy Thresholds",
        "",
    ]
    for name, value in thresholds.items():
        lines.append(f"- {name}: {value}")
    lines.extend(
        [
            "",
            "## Metrics",
            "",
            "| Strategy | Accuracy | Precision | Recall | F1 | Latency ms | FLOPs | Long-window usage |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        if "accuracy" not in row:
            continue
        lines.append(
            f"| {row['strategy']} | {row['accuracy']} | {row['precision']} | {row['recall']} | {row['f1']} | {row['latency_ms']} | {row['flops']} | {row['long_window_usage_rate']} |"
        )
    lines.extend(["", "## Random Mean/Std", ""])
    for row in rows:
        if str(row["strategy"]).endswith("mean_std"):
            lines.append(f"- {row['strategy']}: accuracy {row['accuracy_mean']} +/- {row['accuracy_std']}, F1 {row['f1_mean']} +/- {row['f1_std']}")
    lines.extend(["", "## Judgement", ""])
    long_better = float(long["accuracy"]) > float(short["accuracy"]) or float(long["f1"]) > float(short["f1"])
    lines.append(f"- CNN-2048 better than CNN-1024: {long_better}")
    if not long_better:
        lines.append("- Stop condition: long-window re-diagnosis is not effective under current setting.")
        return "\n".join(lines) + "\n"
    for row in [item for item in rows if str(item["strategy"]).startswith("adaptive_")]:
        suffix = str(row["strategy"]).replace("adaptive_", "")
        random_row = by_name[f"random_{suffix}_mean_std"]
        close_to_long = float(row["accuracy"]) >= float(long["accuracy"]) - 1e-12 or float(row["f1"]) >= float(long["f1"]) - 1e-12
        cheaper_than_long = float(row["flops"]) < float(long["flops"]) and float(row["latency_ms"]) < float(long["latency_ms"])
        beats_random = float(row["accuracy"]) > float(random_row["accuracy_mean"]) or float(row["f1"]) > float(random_row["f1_mean"])
        lines.append(f"- {row['strategy']}: close_to_2048={close_to_long}, cheaper_than_2048={cheaper_than_long}, beats_random_mean={beats_random}")
    if not any(
        (float(row["accuracy"]) > float(by_name[f"random_{str(row['strategy']).replace('adaptive_', '')}_mean_std"]["accuracy_mean"]) or float(row["f1"]) > float(by_name[f"random_{str(row['strategy']).replace('adaptive_', '')}_mean_std"]["f1_mean"]))
        for row in rows
        if str(row["strategy"]).startswith("adaptive_")
    ):
        lines.append("")
        lines.append("Stop condition: Adaptive long-window voting did not outperform random long-window assignment.")
    return "\n".join(lines) + "\n"


def _reset_output_dir(output_dir: Path) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    print(json.dumps(run_adaptive_long_window(), indent=2))
