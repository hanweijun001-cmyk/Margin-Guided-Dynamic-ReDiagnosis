"""Phase 1.2 fixed baseline comparison: CNN vs Transformer1D."""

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
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import CWRUBearingDataset
from data.preprocess_cwru import preprocess_cwru
from evaluate.metrics import classification_metrics, count_parameters, estimate_flops
from models.cnn import CNN1D
from models.transformer1d import Transformer1D


def run_baseline_compare(config_path: str | Path = "configs/phase1.yaml", output_dir: str | Path = "results/baseline_compare") -> Dict[str, object]:
    import torch
    from torch.utils.data import DataLoader

    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    output_dir = Path(output_dir)
    _reset_output_dir(output_dir)

    dataset_cfg = config["dataset"]
    processed_file = Path(dataset_cfg["processed_file"])
    preprocess_cwru(
        raw_dir=dataset_cfg["raw_dir"],
        processed_file=processed_file,
        splits_dir=dataset_cfg["splits_dir"],
        window_size=int(dataset_cfg["window_size"]),
        stride=int(dataset_cfg["stride"]),
        seed=int(dataset_cfg["seed"]),
        train_ratio=float(dataset_cfg["train_ratio"]),
        val_ratio=float(dataset_cfg["validation_ratio"]),
    )

    with np.load(processed_file) as data:
        num_classes = int(len(data["class_names"]))
        class_names = [str(item) for item in data["class_names"].tolist()]
        input_length = int(data["samples"].shape[-1])

    splits_dir = Path(dataset_cfg["splits_dir"])
    batch_size = int(config["training"]["batch_size"])
    train_loader = DataLoader(CWRUBearingDataset(processed_file, splits_dir / "train.csv"), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(CWRUBearingDataset(processed_file, splits_dir / "validation.csv"), batch_size=batch_size)
    test_loader = DataLoader(CWRUBearingDataset(processed_file, splits_dir / "test.csv"), batch_size=batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    protocol = {
        "epochs": 50,
        "batch_size": batch_size,
        "learning_rate": float(config["training"]["learning_rate"]),
        "device": str(device),
        "split_strategy": "fault raw-file split; Normal_0 window split",
    }

    results = []
    model_specs = [
        ("cnn", CNN1D(num_classes=num_classes).to(device)),
        ("transformer1d", Transformer1D(num_classes=num_classes).to(device)),
    ]
    for name, model in model_specs:
        model_dir = output_dir / name
        model_dir.mkdir(parents=True, exist_ok=True)
        result = train_and_evaluate_baseline(
            name=name,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            epochs=protocol["epochs"],
            learning_rate=protocol["learning_rate"],
            input_length=input_length,
            class_names=class_names,
            output_dir=model_dir,
        )
        results.append(result)
        metrics_name = "cnn_metrics.json" if name == "cnn" else "transformer_metrics.json"
        (output_dir / metrics_name).write_text(json.dumps(result, indent=2), encoding="utf-8")

    write_comparison(results, output_dir / "comparison.md", protocol=protocol)
    plot_accuracy_latency(results, output_dir / "accuracy_latency_plot.png")
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    return {"output_dir": str(output_dir), "results": results, "protocol": protocol}


def train_and_evaluate_baseline(
    name: str,
    model,
    train_loader,
    val_loader,
    test_loader,
    device,
    epochs: int,
    learning_rate: float,
    input_length: int,
    class_names: List[str],
    output_dir: Path,
) -> Dict[str, object]:
    import torch
    from torch import nn

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    train_log = output_dir / "training_log.csv"
    best_checkpoint = output_dir / "best_checkpoint.pt"
    best_val_accuracy = -1.0
    history = []
    with train_log.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "validation_accuracy"])
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            model.train()
            losses = []
            for x, y in train_loader:
                x = x.to(device)
                y = y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            val_true, val_pred, _ = predict(model, val_loader, device)
            val_accuracy = float(np.mean(val_true == val_pred))
            row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_accuracy": val_accuracy}
            history.append(row)
            writer.writerow(row)
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "validation_accuracy": val_accuracy}, best_checkpoint)

    checkpoint = torch.load(best_checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    plot_training_curves(history, output_dir)
    y_true, y_pred, latency_ms = predict(model, test_loader, device)
    test_metrics = classification_metrics(y_true, y_pred)
    test_metrics["split"] = "test"
    test_metrics["samples"] = int(len(y_true))
    matrix = compute_confusion_matrix(y_true, y_pred, len(class_names))
    save_confusion_matrix(matrix, class_names, output_dir / "confusion_matrix.png")
    np.savetxt(output_dir / "confusion_matrix.csv", matrix, fmt="%d", delimiter=",")
    return {
        "model": name,
        "best_checkpoint": str(best_checkpoint),
        "best_epoch": int(checkpoint["epoch"]),
        "best_validation_accuracy": float(checkpoint["validation_accuracy"]),
        "training_log": str(train_log),
        "validation_curve": str(output_dir / "validation_curve.png"),
        "train_loss_curve": str(output_dir / "train_loss_curve.png"),
        "confusion_matrix": str(output_dir / "confusion_matrix.png"),
        "test": test_metrics,
        "latency_ms": latency_ms,
        "params": count_parameters(model),
        "flops": estimate_flops(model, (1, 1, input_length)),
    }


def predict(model, loader, device) -> Tuple[np.ndarray, np.ndarray, float]:
    import torch

    model.eval()
    y_true = []
    y_pred = []
    elapsed = 0.0
    samples = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            logits = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            samples += int(x.shape[0])
            y_true.append(y.numpy())
            y_pred.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(y_true), np.concatenate(y_pred), float(elapsed * 1000.0 / max(samples, 1))


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for truth, pred in zip(y_true, y_pred):
        matrix[int(truth), int(pred)] += 1
    return matrix


def save_confusion_matrix(matrix: np.ndarray, class_names: List[str], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_training_curves(history: List[Dict[str, float]], output_dir: Path) -> None:
    epochs = [row["epoch"] for row in history]
    _line_plot(epochs, [row["train_loss"] for row in history], "Train loss", output_dir / "train_loss_curve.png")
    _line_plot(epochs, [row["validation_accuracy"] for row in history], "Validation accuracy", output_dir / "validation_curve.png")


def plot_accuracy_latency(rows: Iterable[Dict[str, object]], output_path: Path) -> None:
    rows = list(rows)
    fig, ax = plt.subplots(figsize=(6, 4))
    for row in rows:
        ax.scatter(float(row["latency_ms"]), float(row["test"]["accuracy"]), label=row["model"])
        ax.annotate(row["model"], (float(row["latency_ms"]), float(row["test"]["accuracy"])), xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("Latency per sample (ms)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("CNN vs Transformer1D")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_comparison(rows: Iterable[Dict[str, object]], output_path: Path, protocol: Dict[str, object] | None = None) -> Path:
    rows = list(rows)
    lines = ["# Phase 1.2 Baseline Comparison", "", "Dynamic Router was not run in this stage.", ""]
    if protocol:
        lines.extend(["## Protocol", ""])
        for key, value in protocol.items():
            lines.append(f"- {key}: `{value}`")
        lines.append("")
    lines.extend(
        [
            "## Test Metrics",
            "",
            "| Model | Best Val Acc | Best Epoch | Test Acc | Precision | Recall | F1 | Latency ms | Params | FLOPs |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        test = row["test"]
        lines.append(
            f"| {row['model']} | {row.get('best_validation_accuracy', '')} | {row.get('best_epoch', '')} | "
            f"{test['accuracy']} | {test['precision']} | {test['recall']} | {test['f1']} | "
            f"{row['latency_ms']} | {row['params']} | {row['flops']} |"
        )
    lines.extend(["", "## Confusion Matrix CSV", ""])
    for row in rows:
        model_dir = output_path.parent / str(row["model"])
        matrix_path = model_dir / "confusion_matrix.csv"
        if matrix_path.exists():
            lines.append(f"### {row['model']}")
            lines.append("")
            lines.append("Rows=true class, columns=predicted class, class order from `data/processed/class_mapping.json`.")
            lines.append("")
            lines.append("```text")
            lines.append(matrix_path.read_text(encoding="utf-8").strip())
            lines.append("```")
            lines.append("")
    lines.extend(
        [
            "## Notes",
            "",
            "- Both models used the same dataset split, optimizer, learning rate, batch size, epoch count, and evaluation protocol.",
            "- Dynamic Router was intentionally not run.",
            "- If validation and test behavior diverge, treat it as a split/distribution diagnostic item before using these experts for routing.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def _line_plot(epochs: List[int], values: List[float], ylabel: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, values, marker="o", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _reset_output_dir(output_dir: Path) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    print(json.dumps(run_baseline_compare(), indent=2))
