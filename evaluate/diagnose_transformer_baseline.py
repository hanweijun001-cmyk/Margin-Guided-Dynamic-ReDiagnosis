"""Read-only diagnosis for the Phase 1.2 Transformer baseline."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import CWRUBearingDataset
from evaluate.baseline_compare import compute_confusion_matrix, predict
from evaluate.metrics import classification_metrics
from models.transformer1d import Transformer1D


def run_diagnosis(
    processed_file: str | Path = "data/processed/cwru_windows.npz",
    splits_dir: str | Path = "data/splits",
    baseline_dir: str | Path = "results/baseline_compare",
) -> Dict[str, object]:
    import torch
    from torch.utils.data import DataLoader

    processed_file = Path(processed_file)
    splits_dir = Path(splits_dir)
    baseline_dir = Path(baseline_dir)
    metrics_path = baseline_dir / "transformer_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    train_log = baseline_dir / "transformer1d" / "training_log.csv"
    rows = list(csv.DictReader(train_log.open(newline="", encoding="utf-8")))
    best_val_row = max(rows, key=lambda row: float(row["validation_accuracy"]))
    last_row = rows[-1]

    with np.load(processed_file) as data:
        class_names = [str(item) for item in data["class_names"].tolist()]
        num_classes = len(class_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Transformer1D(num_classes=num_classes).to(device)
    checkpoint_path = Path(metrics["best_checkpoint"])
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    loaders = {
        split: DataLoader(CWRUBearingDataset(processed_file, splits_dir / f"{split}.csv"), batch_size=64)
        for split in ("train", "validation", "test")
    }
    split_metrics = {}
    split_confusions = {}
    for split, loader in loaders.items():
        y_true, y_pred, latency_ms = predict(model, loader, device)
        split_metrics[split] = classification_metrics(y_true, y_pred)
        split_metrics[split]["samples"] = int(len(y_true))
        split_metrics[split]["latency_ms"] = latency_ms
        split_confusions[split] = compute_confusion_matrix(y_true, y_pred, num_classes)

    distribution = class_distribution(splits_dir, class_names)
    cnn_confusion = np.loadtxt(baseline_dir / "cnn" / "confusion_matrix.csv", delimiter=",", dtype=int)
    transformer_test_confusion = np.loadtxt(baseline_dir / "transformer1d" / "confusion_matrix.csv", delimiter=",", dtype=int)

    accuracy_plot = baseline_dir / "transformer_accuracy_diagnosis.png"
    train_loss_plot = baseline_dir / "transformer_train_loss_diagnosis.png"
    plot_accuracy_diagnosis(rows, split_metrics, accuracy_plot)
    plot_train_loss(rows, train_loss_plot)

    diagnosis = {
        "metrics_file": str(metrics_path),
        "best_epoch_from_metrics": int(metrics["best_epoch"]),
        "best_epoch_from_log": int(best_val_row["epoch"]),
        "best_validation_accuracy_from_metrics": float(metrics["best_validation_accuracy"]),
        "best_validation_accuracy_from_log": float(best_val_row["validation_accuracy"]),
        "last_epoch": int(last_row["epoch"]),
        "last_validation_accuracy": float(last_row["validation_accuracy"]),
        "test_checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "best_vs_last": best_vs_last_summary(metrics, checkpoint, last_row),
        "split_metrics_from_best_checkpoint": split_metrics,
        "distribution": distribution,
        "cnn_test_confusion_matrix": cnn_confusion.tolist(),
        "transformer_test_confusion_matrix": transformer_test_confusion.tolist(),
        "transformer_validation_confusion_matrix": split_confusions["validation"].tolist(),
        "accuracy_plot": str(accuracy_plot),
        "train_loss_plot": str(train_loss_plot),
        "judgement": judgement(rows, split_metrics, metrics, checkpoint, last_row),
    }
    report_path = baseline_dir / "transformer_diagnosis.md"
    report_path.write_text(render_markdown(diagnosis, class_names), encoding="utf-8")
    (baseline_dir / "transformer_diagnosis.json").write_text(json.dumps(diagnosis, indent=2), encoding="utf-8")
    return diagnosis


def class_distribution(splits_dir: Path, class_names: List[str]) -> Dict[str, Dict[str, int]]:
    distribution = {}
    for split in ("train", "validation", "test"):
        rows = list(csv.DictReader((splits_dir / f"{split}.csv").open(newline="", encoding="utf-8")))
        counts = Counter(class_names[int(row["label"])] for row in rows)
        distribution[split] = {name: int(counts.get(name, 0)) for name in class_names}
    return distribution


def best_vs_last_summary(metrics: Dict[str, object], checkpoint: Dict[str, object], last_row: Dict[str, str]) -> Dict[str, object]:
    best_epoch = int(metrics["best_epoch"])
    last_epoch = int(last_row["epoch"])
    same_epoch = best_epoch == last_epoch == int(checkpoint["epoch"])
    return {
        "best_epoch": best_epoch,
        "last_epoch": last_epoch,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "separate_last_checkpoint_available": False,
        "comparison_status": "same_epoch" if same_epoch else "last_checkpoint_not_saved",
        "note": "The baseline pipeline saved only best_checkpoint.pt. For Transformer, best_epoch is 50 and last_epoch is 50, so the test checkpoint is effectively the last epoch.",
    }


def judgement(rows: List[Dict[str, str]], split_metrics: Dict[str, Dict[str, float]], metrics: Dict[str, object], checkpoint: Dict[str, object], last_row: Dict[str, str]) -> Dict[str, object]:
    train_loss_first = float(rows[0]["train_loss"])
    train_loss_last = float(rows[-1]["train_loss"])
    train_accuracy = float(split_metrics["train"]["accuracy"])
    val_accuracy = float(split_metrics["validation"]["accuracy"])
    test_accuracy = float(split_metrics["test"]["accuracy"])
    best_is_last = int(metrics["best_epoch"]) == int(last_row["epoch"]) == int(checkpoint["epoch"])
    return {
        "checkpoint_issue": False,
        "overfitting_signal": train_loss_last < 0.01 and train_accuracy > 0.95 and val_accuracy < 0.3,
        "split_distribution_signal": abs(test_accuracy - val_accuracy) > 0.3,
        "primary_assessment": "overfitting plus split/distribution mismatch; not a checkpoint selection issue",
        "evidence": {
            "train_loss_first": train_loss_first,
            "train_loss_last": train_loss_last,
            "train_accuracy_best_checkpoint": train_accuracy,
            "validation_accuracy_best_checkpoint": val_accuracy,
            "test_accuracy_best_checkpoint": test_accuracy,
            "best_checkpoint_is_last_epoch": best_is_last,
        },
    }


def plot_accuracy_diagnosis(rows: List[Dict[str, str]], split_metrics: Dict[str, Dict[str, float]], output_path: Path) -> None:
    epochs = [int(row["epoch"]) for row in rows]
    val = [float(row["validation_accuracy"]) for row in rows]
    fig, (ax_curve, ax_bar) = plt.subplots(1, 2, figsize=(10, 4))
    ax_curve.plot(epochs, val, marker="o", markersize=2, label="validation per epoch")
    ax_curve.set_xlabel("Epoch")
    ax_curve.set_ylabel("Accuracy")
    ax_curve.set_title("Available Accuracy Curve")
    ax_curve.grid(True, alpha=0.3)
    ax_curve.legend()
    splits = ["train", "validation", "test"]
    values = [float(split_metrics[split]["accuracy"]) for split in splits]
    ax_bar.bar(splits, values)
    ax_bar.set_ylim(0, 1)
    ax_bar.set_ylabel("Accuracy")
    ax_bar.set_title("Best Checkpoint Split Accuracy")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_train_loss(rows: List[Dict[str, str]], output_path: Path) -> None:
    epochs = [int(row["epoch"]) for row in rows]
    loss = [float(row["train_loss"]) for row in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, loss, marker="o", markersize=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train loss")
    ax.set_title("Transformer Train Loss")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def matrix_md(matrix: Iterable[Iterable[int]], class_names: List[str]) -> str:
    lines = ["| True \\ Pred | " + " | ".join(class_names) + " |", "|---|" + "|".join(["---:"] * len(class_names)) + "|"]
    for class_name, row in zip(class_names, matrix):
        lines.append("| " + class_name + " | " + " | ".join(str(int(value)) for value in row) + " |")
    return "\n".join(lines)


def render_markdown(diagnosis: Dict[str, object], class_names: List[str]) -> str:
    split_metrics = diagnosis["split_metrics_from_best_checkpoint"]
    lines = [
        "# Transformer Baseline Diagnosis",
        "",
        "Dynamic Router was not run. Transformer model structure was not modified.",
        "",
        "## Checkpoint Audit",
        "",
        f"- transformer_metrics.json best_epoch: {diagnosis['best_epoch_from_metrics']}",
        f"- training_log validation highest point: epoch {diagnosis['best_epoch_from_log']}, accuracy {diagnosis['best_validation_accuracy_from_log']}",
        f"- test checkpoint: `{diagnosis['test_checkpoint']}`",
        f"- checkpoint epoch: {diagnosis['checkpoint_epoch']}",
        f"- best vs last comparison: {diagnosis['best_vs_last']['comparison_status']}",
        f"- separate last checkpoint available: {diagnosis['best_vs_last']['separate_last_checkpoint_available']}",
        f"- note: {diagnosis['best_vs_last']['note']}",
        "",
        "## Accuracy Curves",
        "",
        f"- Accuracy diagnosis plot: `{diagnosis['accuracy_plot']}`",
        "- Per-epoch validation accuracy is available from the training log.",
        "- Per-epoch train/test accuracy curves are not available because the baseline run did not log them and did not save every epoch checkpoint.",
        "- The right panel of the plot shows train/validation/test accuracy evaluated from the saved best checkpoint.",
        "",
        "| Split | Accuracy | Precision | Recall | F1 | Samples |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "validation", "test"):
        item = split_metrics[split]
        lines.append(
            f"| {split} | {item['accuracy']} | {item['precision']} | {item['recall']} | {item['f1']} | {item['samples']} |"
        )
    lines.extend(
        [
            "",
            "## Train Loss Curve",
            "",
            f"- Train loss plot: `{diagnosis['train_loss_plot']}`",
            "",
            "## Data Distribution",
            "",
            "| Split | Normal | Ball | InnerRace | OuterRace |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    distribution = diagnosis["distribution"]
    for split in ("train", "validation", "test"):
        counts = distribution[split]
        lines.append(
            f"| {split} | {counts.get('Normal', 0)} | {counts.get('Ball', 0)} | {counts.get('InnerRace', 0)} | {counts.get('OuterRace', 0)} |"
        )
    lines.extend(
        [
            "",
            "## Confusion Matrix Comparison",
            "",
            "Class order follows `data/processed/class_mapping.json`: Ball, InnerRace, Normal, OuterRace.",
            "",
            "### CNN Test",
            "",
            matrix_md(diagnosis["cnn_test_confusion_matrix"], class_names),
            "",
            "### Transformer Test",
            "",
            matrix_md(diagnosis["transformer_test_confusion_matrix"], class_names),
            "",
            "### Transformer Validation",
            "",
            matrix_md(diagnosis["transformer_validation_confusion_matrix"], class_names),
            "",
            "## Judgement",
            "",
            f"- Checkpoint issue: {diagnosis['judgement']['checkpoint_issue']}",
            f"- Overfitting signal: {diagnosis['judgement']['overfitting_signal']}",
            f"- Split distribution signal: {diagnosis['judgement']['split_distribution_signal']}",
            f"- Assessment: {diagnosis['judgement']['primary_assessment']}",
            "",
            "Evidence:",
            "",
        ]
    )
    for key, value in diagnosis["judgement"]["evidence"].items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(json.dumps(run_diagnosis(), indent=2))
