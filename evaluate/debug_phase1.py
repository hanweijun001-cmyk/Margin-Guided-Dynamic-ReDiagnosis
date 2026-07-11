"""Debug utilities for Phase 1 data and CNN baseline."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import CWRUBearingDataset
from evaluate.metrics import classification_metrics, count_parameters, estimate_flops
from models.cnn import CNN1D
from train.phase1_train import train_model


def run_debug(
    processed_file: str | Path = "data/processed/cwru_windows.npz",
    splits_dir: str | Path = "data/splits",
    output_dir: str | Path = "results/debug",
    epochs: int = 5,
    batch_size: int = 64,
    learning_rate: float = 0.001,
) -> Dict[str, object]:
    import torch
    from torch.utils.data import DataLoader

    processed_file = Path(processed_file)
    splits_dir = Path(splits_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    distribution = write_class_distribution(processed_file, splits_dir, output_dir / "class_distribution.md")
    save_waveforms(processed_file, splits_dir, output_dir / "waveforms")

    with np.load(processed_file) as data:
        num_classes = int(len(data["class_names"]))
        input_length = int(data["samples"].shape[-1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = CWRUBearingDataset(processed_file, splits_dir / "train.csv")
    val_ds = CWRUBearingDataset(processed_file, splits_dir / "validation.csv")
    test_ds = CWRUBearingDataset(processed_file, splits_dir / "test.csv")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    model = CNN1D(num_classes=num_classes).to(device)
    train_log = output_dir / "cnn_debug_training_log.csv"
    train_model(model, train_loader, val_loader, device, epochs=epochs, learning_rate=learning_rate, log_path=train_log)
    plot_training_curves(train_log, output_dir)
    metrics = {
        "model": "cnn_debug",
        "device": str(device),
        "params": count_parameters(model),
        "flops": estimate_flops(model, (1, 1, input_length)),
        "validation": _evaluate_split(model, val_loader, device, split_name="validation"),
        "test": _evaluate_split(model, test_loader, device, split_name="test"),
        "curves": {
            "train_loss_curve": str(output_dir / "train_loss_curve.png"),
            "val_accuracy_curve": str(output_dir / "val_accuracy_curve.png"),
            "training_log": str(train_log),
        },
    }
    metrics_path = output_dir / "cnn_debug_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    torch.save({"model_state_dict": model.state_dict(), "num_classes": num_classes}, output_dir / "cnn_debug_checkpoint.pt")
    return {"distribution": distribution, "metrics": metrics, "output_dir": str(output_dir)}


def write_class_distribution(processed_file: Path, splits_dir: Path, output_path: Path) -> Dict[str, object]:
    with np.load(processed_file) as data:
        class_names = [str(item) for item in data["class_names"].tolist()]
    id_to_class = {idx: name for idx, name in enumerate(class_names)}
    summary = {"label_mapping": id_to_class, "splits": {}}
    for split in ("train", "validation", "test"):
        rows = list(csv.DictReader((splits_dir / f"{split}.csv").open(newline="", encoding="utf-8")))
        counts = Counter(int(row["label"]) for row in rows)
        source_counts = defaultdict(Counter)
        for row in rows:
            source_counts[row.get("source_file", "")][int(row["label"])] += 1
        summary["splits"][split] = {
            "samples": len(rows),
            "class_counts": {id_to_class[label]: count for label, count in sorted(counts.items())},
            "source_files": {
                source: {id_to_class[label]: count for label, count in counts_by_label.items()}
                for source, counts_by_label in source_counts.items()
            },
        }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_distribution_md(summary), encoding="utf-8")
    (output_path.with_suffix(".json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def save_waveforms(processed_file: Path, splits_dir: Path, output_dir: Path, per_class: int = 10) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(processed_file) as data:
        samples = data["samples"].astype(np.float32)
        labels = data["labels"].astype(np.int64)
        class_names = [str(item) for item in data["class_names"].tolist()]
    split_rows = []
    for split in ("train", "validation", "test"):
        split_rows.extend(csv.DictReader((splits_dir / f"{split}.csv").open(newline="", encoding="utf-8")))
    by_label = defaultdict(list)
    for row in split_rows:
        label = int(row["label"])
        if len(by_label[label]) < per_class:
            by_label[label].append(int(row["index"]))
    for label, indices in by_label.items():
        class_dir = output_dir / f"{label}_{class_names[label]}"
        class_dir.mkdir(parents=True, exist_ok=True)
        for rank, idx in enumerate(indices, start=1):
            fig, ax = plt.subplots(figsize=(8, 2.4))
            ax.plot(samples[idx], linewidth=0.8)
            ax.set_title(f"{class_names[label]} sample {rank} index {idx}")
            ax.set_xlabel("Time index")
            ax.set_ylabel("Normalized DE")
            ax.grid(True, alpha=0.25)
            fig.tight_layout()
            fig.savefig(class_dir / f"waveform_{rank:02d}_idx_{idx}.png", dpi=150)
            plt.close(fig)


def plot_training_curves(train_log: Path, output_dir: Path) -> None:
    rows = list(csv.DictReader(train_log.open(newline="", encoding="utf-8")))
    epochs = [int(row["epoch"]) for row in rows]
    losses = [float(row["train_loss"]) for row in rows]
    val_acc = [float(row["validation_accuracy"]) for row in rows]
    _line_plot(epochs, losses, "Epoch", "Train loss", "CNN Train Loss", output_dir / "train_loss_curve.png")
    _line_plot(epochs, val_acc, "Epoch", "Validation accuracy", "CNN Validation Accuracy", output_dir / "val_accuracy_curve.png")


def _evaluate_split(model, loader, device, split_name: str):
    y_true, y_pred = _predict(model, loader, device)
    metrics = classification_metrics(y_true, y_pred)
    metrics["split"] = split_name
    metrics["samples"] = int(len(y_true))
    return metrics


def _predict(model, loader, device):
    import torch

    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(dim=1).cpu().numpy()
            y_true.append(y.numpy())
            y_pred.append(pred)
    return np.concatenate(y_true), np.concatenate(y_pred)


def _line_plot(x, y, xlabel: str, ylabel: str, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, y, marker="o")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _distribution_md(summary: Dict[str, object]) -> str:
    lines = ["# Phase 1 Class Distribution", "", "## Label Mapping", ""]
    for label, class_name in summary["label_mapping"].items():
        lines.append(f"- {label}: {class_name}")
    lines.append("")
    for split, item in summary["splits"].items():
        lines.extend([f"## {split}", "", f"- Samples: {item['samples']}", "", "| Class | Count |", "|---|---:|"])
        for class_name, count in item["class_counts"].items():
            lines.append(f"| {class_name} | {count} |")
        lines.extend(["", "### Source Files", ""])
        for source, counts in item["source_files"].items():
            rendered = ", ".join(f"{name}: {count}" for name, count in counts.items())
            lines.append(f"- `{source}`: {rendered}")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(json.dumps(run_debug(), indent=2))
