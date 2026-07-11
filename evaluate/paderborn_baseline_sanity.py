"""Paderborn Stage 3 CPU sanity run for fixed baseline models.

This script intentionally avoids Dynamic Router/adaptive inference. It is a
small pipeline check for the in-condition Paderborn baseline path.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import time
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate.metrics import classification_metrics, count_parameters, estimate_flops
from models.cnn import CNN1D
from models.resnet1d import ResNet1D


RAW_DIR = Path("data/paderborn/raw")
DEFAULT_SPLITS_DIR = Path("data/paderborn/splits/in_condition")
DEFAULT_OUTPUT_DIR = Path("results/paderborn/baseline_sanity/in_condition")
EXCLUDED_RELATIVE_PATH = "KA08/KA08/N15_M01_F10_KA08_2.mat"
CLASS_NAMES = ["healthy", "inner_race", "outer_race"]
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
WINDOW_LENGTH = 2048
BATCH_SIZE = 64
DEFAULT_EPOCHS = 5
LEARNING_RATE = 0.001
DEVICE = torch.device("cpu")
RANDOM_SEED = 42


@dataclass(frozen=True)
class Sample:
    signal: np.ndarray
    label: int


class PaderbornWindowDataset(Dataset):
    def __init__(self, samples: List[Sample]):
        if not samples:
            raise ValueError("PaderbornWindowDataset received no samples.")
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        item = self.samples[index]
        x = torch.from_numpy(item.signal).unsqueeze(0)
        y = torch.tensor(item.label, dtype=torch.long)
        return x, y


def main() -> None:
    global BATCH_SIZE, LEARNING_RATE, WINDOW_LENGTH, DEVICE
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--splits-dir", default=str(DEFAULT_SPLITS_DIR))
    parser.add_argument("--split-name", default="in_condition")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--window-length", type=int, default=WINDOW_LENGTH)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    splits_dir = Path(args.splits_dir)
    epochs = int(args.epochs)
    BATCH_SIZE = int(args.batch_size)
    LEARNING_RATE = float(args.learning_rate)
    WINDOW_LENGTH = int(args.window_length)
    DEVICE = select_device(args.device)

    torch.manual_seed(RANDOM_SEED)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    _reset_output_dir(output_dir)

    split_rows = {split: _read_split_rows(splits_dir / f"{split}_files.csv") for split in ("train", "validation", "test")}
    datasets, data_report = build_datasets(split_rows)
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=BATCH_SIZE, shuffle=True),
        "validation": DataLoader(datasets["validation"], batch_size=BATCH_SIZE, shuffle=False),
        "test": DataLoader(datasets["test"], batch_size=BATCH_SIZE, shuffle=False),
    }

    protocol = {
        "stage": "Paderborn Stage 3 baseline",
        "split": args.split_name,
        "splits_dir": str(splits_dir),
        "models": ["cnn", "resnet1d"],
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "window_length": WINDOW_LENGTH,
        "window_stride": WINDOW_LENGTH,
        "device": str(DEVICE),
        "dynamic_router_run": False,
        "adaptive_inference_run": False,
        "excluded_relative_path": EXCLUDED_RELATIVE_PATH,
        "class_names": CLASS_NAMES,
        "data_report": data_report,
    }
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    results = []
    for name, model in (
        ("cnn", CNN1D(num_classes=len(CLASS_NAMES))),
        ("resnet1d", ResNet1D(num_classes=len(CLASS_NAMES))),
    ):
        model_dir = output_dir / name
        model_dir.mkdir(parents=True, exist_ok=True)
        result = train_and_evaluate(name, model.to(DEVICE), loaders, model_dir, epochs)
        results.append(result)
        (model_dir / "test_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    write_summary_outputs(results, protocol, output_dir)
    print(json.dumps({"output_dir": str(output_dir), "results": results}, indent=2))


def build_datasets(split_rows: Dict[str, List[Dict[str, str]]]) -> Tuple[Dict[str, PaderbornWindowDataset], Dict[str, object]]:
    datasets: Dict[str, PaderbornWindowDataset] = {}
    report: Dict[str, object] = {}
    for split, rows in split_rows.items():
        samples: List[Sample] = []
        skipped = []
        for row in rows:
            rel_path = row["relative_path"].replace("\\", "/")
            if rel_path == EXCLUDED_RELATIVE_PATH:
                skipped.append({"relative_path": rel_path, "reason": "explicitly excluded unreadable file"})
                continue
            label = CLASS_TO_INDEX[row["class_label"]]
            mat_path = RAW_DIR / rel_path
            signal = load_vibration_signal(mat_path)
            windows = make_windows(signal, WINDOW_LENGTH)
            samples.extend(Sample(window, label) for window in windows)
        datasets[split] = PaderbornWindowDataset(samples)
        report[split] = {
            "raw_files": len(rows),
            "windows": len(samples),
            "skipped": skipped,
            "class_counts_raw_files": _count_labels(rows),
            "class_counts_windows": _count_sample_labels(samples),
        }
    return datasets, report


def load_vibration_signal(path: Path) -> np.ndarray:
    mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    keys = [key for key in mat.keys() if not key.startswith("__")]
    if len(keys) != 1:
        raise ValueError(f"Expected one top-level measurement in {path}, found {keys}")
    root = mat[keys[0]]
    y_items = np.atleast_1d(getattr(root, "Y"))
    for item in y_items:
        if str(getattr(item, "Name", "")) == "vibration_1":
            data = np.asarray(getattr(item, "Data"), dtype=np.float32).reshape(-1)
            if data.size < WINDOW_LENGTH:
                raise ValueError(f"Signal shorter than window length in {path}: {data.size}")
            mean = float(data.mean())
            std = float(data.std())
            if std <= 0.0:
                raise ValueError(f"Signal has zero standard deviation in {path}")
            return ((data - mean) / std).astype(np.float32)
    raise ValueError(f"Could not find vibration_1 channel in {path}")


def make_windows(signal: np.ndarray, window_length: int) -> List[np.ndarray]:
    usable = (signal.size // window_length) * window_length
    trimmed = signal[:usable]
    return [window.copy() for window in trimmed.reshape(-1, window_length)]


def train_and_evaluate(name: str, model: nn.Module, loaders: Dict[str, DataLoader], output_dir: Path, epochs: int) -> Dict[str, object]:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_state = None
    best_val_accuracy = -1.0
    best_epoch = 0
    history = []
    start_train = time.perf_counter()

    best_checkpoint = output_dir / "best_checkpoint.pt"
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y in loaders["train"]:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        train_loss = float(np.mean(losses))
        val_true, val_pred, _ = predict(model, loaders["validation"])
        val_accuracy = float(np.mean(val_true == val_pred))
        row = {"epoch": epoch, "train_loss": train_loss, "validation_accuracy": val_accuracy}
        history.append(row)
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save(
                {"model_state_dict": best_state, "epoch": best_epoch, "validation_accuracy": best_val_accuracy},
                best_checkpoint,
            )
        print(f"{name} epoch={epoch} train_loss={train_loss:.6f} val_acc={val_accuracy:.6f}", flush=True)

    training_time_seconds = float(time.perf_counter() - start_train)
    if best_state is None:
        raise RuntimeError(f"No checkpoint state was captured for {name}.")
    model.load_state_dict(best_state)

    write_training_log(history, output_dir / "training_log.csv")
    plot_line([row["epoch"] for row in history], [row["train_loss"] for row in history], "Train loss", output_dir / "train_loss.png")
    plot_line([row["epoch"] for row in history], [row["validation_accuracy"] for row in history], "Validation accuracy", output_dir / "val_accuracy.png")

    y_true, y_pred, latency_ms = predict(model, loaders["test"])
    test_metrics = classification_metrics(y_true, y_pred)
    test_metrics["samples"] = int(len(y_true))
    matrix = compute_confusion_matrix(y_true, y_pred, len(CLASS_NAMES))
    save_confusion_matrix(matrix, output_dir / "confusion_matrix.png")
    np.savetxt(output_dir / "confusion_matrix.csv", matrix, fmt="%d", delimiter=",")

    first_loss = float(history[0]["train_loss"])
    last_loss = float(history[-1]["train_loss"])
    result = {
        "model": name,
        "best_validation_accuracy": float(best_val_accuracy),
        "best_epoch": int(best_epoch),
        "test_accuracy": float(test_metrics["accuracy"]),
        "precision": float(test_metrics["precision"]),
        "recall": float(test_metrics["recall"]),
        "f1": float(test_metrics["f1"]),
        "params": count_parameters(model),
        "flops": estimate_model_flops(model),
        "latency_ms": latency_ms,
        "training_time_seconds": training_time_seconds,
        "training_time_minutes": training_time_seconds / 60.0,
        "estimated_50_epoch_training_time_minutes": training_time_seconds / epochs * 50.0 / 60.0,
        "first_epoch_train_loss": first_loss,
        "last_epoch_train_loss": last_loss,
        "loss_decreased": bool(last_loss < first_loss),
        "test": test_metrics,
    }
    return result


def predict(model: nn.Module, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    y_true = []
    y_pred = []
    elapsed = 0.0
    samples = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            logits = model(x)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            samples += int(x.shape[0])
            y_true.append(y.numpy())
            y_pred.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(y_true), np.concatenate(y_pred), float(elapsed * 1000.0 / max(samples, 1))


def select_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return torch.device(device_arg)


def estimate_model_flops(model: nn.Module) -> int | None:
    original_device = next(model.parameters()).device
    model_cpu = model.to("cpu")
    value = estimate_flops(model_cpu, (1, 1, WINDOW_LENGTH))
    model.to(original_device)
    return value


def write_summary_outputs(results: List[Dict[str, object]], protocol: Dict[str, object], output_dir: Path) -> None:
    metrics_rows = [
        {
            "model": row["model"],
            "best_validation_accuracy": row["best_validation_accuracy"],
            "best_epoch": row["best_epoch"],
            "test_accuracy": row["test_accuracy"],
            "precision": row["precision"],
            "recall": row["recall"],
            "f1": row["f1"],
            "params": row["params"],
            "flops": row["flops"],
            "latency_ms": row["latency_ms"],
            "training_time_seconds": row["training_time_seconds"],
            "training_time_minutes": row["training_time_minutes"],
            "estimated_50_epoch_training_time_minutes": row["estimated_50_epoch_training_time_minutes"],
            "loss_decreased": row["loss_decreased"],
        }
        for row in results
    ]
    write_dict_csv(metrics_rows, output_dir / "metrics.csv")
    (output_dir / "metrics.json").write_text(json.dumps({"protocol": protocol, "results": results}, indent=2), encoding="utf-8")
    plot_accuracy_latency(results, output_dir / "accuracy_latency_plot.png")
    write_comparison(results, protocol, output_dir / "comparison.md")


def write_comparison(results: List[Dict[str, object]], protocol: Dict[str, object], output_path: Path) -> None:
    lines = [
        "# Paderborn Baseline Preview",
        "",
        f"This is a {protocol['epochs']} epoch CPU formal baseline preview, not a final paper result.",
        "",
        "Dynamic Router and adaptive inference were not run.",
        "",
        "## Protocol",
        "",
    ]
    for key in ("split", "epochs", "batch_size", "learning_rate", "window_length", "device", "excluded_relative_path"):
        lines.append(f"- {key}: `{protocol[key]}`")
    lines.extend(
        [
            "",
            "## Results",
            "",
            "| Model | Best Val Acc | Best Epoch | Test Acc | Precision | Recall | F1 | Params | FLOPs | Latency ms/sample | Training min | Est. 50 epoch min | Loss decreased |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in results:
        lines.append(
            f"| {row['model']} | {row['best_validation_accuracy']:.6f} | {row['best_epoch']} | "
            f"{row['test_accuracy']:.6f} | {row['precision']:.6f} | {row['recall']:.6f} | {row['f1']:.6f} | "
            f"{row['params']} | {row['flops']} | {row['latency_ms']:.6f} | "
            f"{row['training_time_minutes']:.3f} | {row['estimated_50_epoch_training_time_minutes']:.3f} | {row['loss_decreased']} |"
        )
    lines.extend(["", "## Sanity Judgement", ""])
    for row in results:
        trend = "下降" if row["loss_decreased"] else "未下降"
        lines.append(f"- {row['model']}: training loss {trend} ({row['first_epoch_train_loss']:.6f} -> {row['last_epoch_train_loss']:.6f}).")
    slowest_50_epoch = max(float(row["estimated_50_epoch_training_time_minutes"]) for row in results)
    lines.append(f"- CPU estimated formal 50 epoch time, per model: up to {slowest_50_epoch:.2f} minutes based on this {protocol['epochs']} epoch run.")
    lines.append("- Formal experiments are still recommended on AutoDL/NVIDIA GPU if many repeated runs, cross-condition runs, or larger sweeps are needed.")
    lines.append("- The 5 epoch metrics above must not be treated as final accuracy results.")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_accuracy_latency(results: Iterable[Dict[str, object]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for row in results:
        ax.scatter(float(row["latency_ms"]), float(row["test_accuracy"]), label=str(row["model"]))
        ax.annotate(str(row["model"]), (float(row["latency_ms"]), float(row["test_accuracy"])), xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("Latency per sample (ms)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Paderborn sanity: accuracy vs latency")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_confusion_matrix(matrix: np.ndarray, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, str(int(matrix[row, col])), ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_line(epochs: List[int], values: List[float], ylabel: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, values, marker="o")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_training_log(history: List[Dict[str, float]], output_path: Path) -> None:
    write_dict_csv(history, output_path)


def write_dict_csv(rows: List[Dict[str, object]], output_path: Path) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {output_path}")
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for truth, pred in zip(y_true, y_pred):
        matrix[int(truth), int(pred)] += 1
    return matrix


def _read_split_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")
    return list(csv.DictReader(path.open(newline="", encoding="utf-8")))


def _count_labels(rows: List[Dict[str, str]]) -> Dict[str, int]:
    counts = {name: 0 for name in CLASS_NAMES}
    for row in rows:
        counts[row["class_label"]] += 1
    return counts


def _count_sample_labels(samples: List[Sample]) -> Dict[str, int]:
    counts = {name: 0 for name in CLASS_NAMES}
    for sample in samples:
        counts[CLASS_NAMES[sample.label]] += 1
    return counts


def _reset_output_dir(output_dir: Path) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    main()
