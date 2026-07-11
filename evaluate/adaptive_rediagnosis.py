"""Adaptive Re-diagnosis Pilot using a fixed CNN fast diagnostic model."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate.metrics import classification_metrics, estimate_flops
from models.cnn import CNN1D
from models.difficulty import prediction_entropy


def entropy_thresholds(validation_entropies: np.ndarray) -> Dict[str, float]:
    validation_entropies = np.asarray(validation_entropies, dtype=np.float64)
    return {
        "top25": float(np.quantile(validation_entropies, 0.75)),
        "top50": float(np.quantile(validation_entropies, 0.50)),
        "top75": float(np.quantile(validation_entropies, 0.25)),
    }


def neighbor_indices(index: int, source_files: np.ndarray) -> List[int]:
    source = source_files[index]
    left = index - 1 if index - 1 >= 0 and source_files[index - 1] == source else index
    right = index + 1 if index + 1 < len(source_files) and source_files[index + 1] == source else index
    return [int(left), int(index), int(right)]


def adaptive_predictions(center_probs: np.ndarray, voted_probs: np.ndarray, entropies: np.ndarray, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    mask = np.asarray(entropies) >= threshold
    center_pred = np.argmax(center_probs, axis=1)
    voted_pred = np.argmax(voted_probs, axis=1)
    return np.where(mask, voted_pred, center_pred).astype(np.int64), mask.astype(bool)


def run_adaptive_rediagnosis(
    processed_file: str | Path = "data/processed/cwru_windows.npz",
    splits_dir: str | Path = "data/splits",
    checkpoint_path: str | Path = "results/baseline_compare/cnn/best_checkpoint.pt",
    output_dir: str | Path = "results/adaptive_rediagnosis",
) -> Dict[str, object]:
    import torch

    processed_file = Path(processed_file)
    splits_dir = Path(splits_dir)
    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with np.load(processed_file) as data:
        samples = data["samples"].astype(np.float32)
        labels = data["labels"].astype(np.int64)
        source_files = data["source_files"].astype(str)
        class_names = [str(item) for item in data["class_names"].tolist()]
    split_indices = {split: read_split_indices(splits_dir / f"{split}.csv") for split in ("validation", "test")}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN1D(num_classes=len(class_names)).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    val_center_probs, per_window_latency_ms = predict_indices(model, samples, split_indices["validation"], device)
    val_entropies = np.asarray([prediction_entropy(row) for row in val_center_probs], dtype=np.float64)
    thresholds = entropy_thresholds(val_entropies)

    test_indices = split_indices["test"]
    test_labels = labels[test_indices]
    center_probs, measured_center_latency_ms = predict_indices(model, samples, test_indices, device)
    center_entropies = np.asarray([prediction_entropy(row) for row in center_probs], dtype=np.float64)
    voted_probs = voting_probabilities(model, samples, test_indices, source_files, device)

    latency_per_window_ms = float(np.mean([per_window_latency_ms, measured_center_latency_ms]))
    flops_per_window = estimate_flops(model, (1, 1, int(samples.shape[-1])))
    rows = []
    details = {}

    rows.append(strategy_row("cnn_single_window", test_labels, np.argmax(center_probs, axis=1), latency_per_window_ms, 0.0, 0.0, flops_per_window))
    rows.append(strategy_row("cnn_all_voting", test_labels, np.argmax(voted_probs, axis=1), latency_per_window_ms * 3.0, 2.0, 1.0, flops_per_window))

    for name, threshold in thresholds.items():
        preds, mask = adaptive_predictions(center_probs, voted_probs, center_entropies, threshold)
        voting_rate = float(mask.mean())
        rows.append(
            strategy_row(
                f"adaptive_{name}",
                test_labels,
                preds,
                latency_per_window_ms * (1.0 + 2.0 * voting_rate),
                2.0 * voting_rate,
                voting_rate,
                flops_per_window,
            )
        )
        details[f"adaptive_{name}"] = {"threshold": threshold, "voted_indices": np.where(mask)[0].astype(int).tolist()}
        random_rows = []
        for seed in (0, 1, 2):
            random_mask = random_mask_like(mask, seed)
            random_pred = np.where(random_mask, np.argmax(voted_probs, axis=1), np.argmax(center_probs, axis=1))
            random_rows.append(
                strategy_row(
                    f"random_{name}_seed{seed}",
                    test_labels,
                    random_pred,
                    latency_per_window_ms * (1.0 + 2.0 * float(random_mask.mean())),
                    2.0 * float(random_mask.mean()),
                    float(random_mask.mean()),
                    flops_per_window,
                )
            )
        rows.extend(random_rows)
        rows.append(mean_std_random_row(name, random_rows))

    write_outputs(rows, details, thresholds, val_entropies, center_entropies, output_dir)
    return {"output_dir": str(output_dir), "thresholds": thresholds, "rows": rows}


def read_split_indices(path: Path) -> np.ndarray:
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    return np.asarray([int(row["index"]) for row in rows], dtype=np.int64)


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


def voting_probabilities(model, samples: np.ndarray, indices: np.ndarray, source_files: np.ndarray, device) -> np.ndarray:
    voted = []
    for index in indices:
        neighbors = np.asarray(neighbor_indices(int(index), source_files), dtype=np.int64)
        probs, _ = predict_indices(model, samples, neighbors, device, batch_size=3)
        voted.append(probs.mean(axis=0))
    return np.asarray(voted, dtype=np.float32)


def random_mask_like(mask: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_vote = int(mask.sum())
    selected = np.zeros(mask.shape[0], dtype=bool)
    if n_vote > 0:
        selected[rng.choice(mask.shape[0], size=n_vote, replace=False)] = True
    return selected


def strategy_row(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    latency_ms: float,
    extra_windows_per_sample: float,
    voting_rate: float,
    flops_per_window: int | None,
) -> Dict[str, object]:
    metrics = classification_metrics(y_true, y_pred)
    return {
        "strategy": name,
        **metrics,
        "latency_ms": float(latency_ms),
        "extra_windows_per_sample": float(extra_windows_per_sample),
        "voting_rate": float(voting_rate),
        "flops_estimate": None if flops_per_window is None else int(flops_per_window * (1.0 + extra_windows_per_sample)),
    }


def mean_std_random_row(name: str, random_rows: List[Dict[str, object]]) -> Dict[str, object]:
    fields = ["accuracy", "precision", "recall", "f1", "latency_ms", "extra_windows_per_sample", "voting_rate", "flops_estimate"]
    row: Dict[str, object] = {"strategy": f"random_{name}_mean_std"}
    for field in fields:
        values = np.asarray([float(item[field]) for item in random_rows], dtype=np.float64)
        row[f"{field}_mean"] = float(values.mean())
        row[f"{field}_std"] = float(values.std(ddof=0))
    return row


def write_outputs(rows, details, thresholds, val_entropies, test_entropies, output_dir: Path) -> None:
    (output_dir / "metrics.json").write_text(json.dumps({"thresholds": thresholds, "rows": rows, "details": details}, indent=2), encoding="utf-8")
    write_metrics_csv(rows, output_dir / "metrics.csv")
    plot_accuracy_latency(rows, output_dir / "accuracy_latency_plot.png")
    plot_entropy_distribution(val_entropies, test_entropies, thresholds, output_dir / "entropy_distribution.png")
    plot_voting_rate_vs_accuracy(rows, output_dir / "voting_rate_vs_accuracy.png")
    (output_dir / "comparison.md").write_text(comparison_md(rows, thresholds), encoding="utf-8")


def write_metrics_csv(rows: Iterable[Dict[str, object]], path: Path) -> None:
    rows = list(rows)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_accuracy_latency(rows: Iterable[Dict[str, object]], path: Path) -> None:
    rows = [row for row in rows if "accuracy" in row and not str(row["strategy"]).startswith("random_")]
    fig, ax = plt.subplots(figsize=(6, 4))
    for row in rows:
        ax.scatter(float(row["latency_ms"]), float(row["accuracy"]))
        ax.annotate(str(row["strategy"]), (float(row["latency_ms"]), float(row["accuracy"])), xytext=(5, 5), textcoords="offset points", fontsize=8)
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
    ax.set_xlabel("Prediction entropy")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_voting_rate_vs_accuracy(rows, path: Path) -> None:
    rows = [row for row in rows if "accuracy" in row and (str(row["strategy"]).startswith("adaptive") or row["strategy"] in ("cnn_single_window", "cnn_all_voting"))]
    fig, ax = plt.subplots(figsize=(6, 4))
    for row in rows:
        ax.scatter(float(row["voting_rate"]), float(row["accuracy"]))
        ax.annotate(str(row["strategy"]), (float(row["voting_rate"]), float(row["accuracy"])), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Voting rate")
    ax.set_ylabel("Accuracy")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def comparison_md(rows: List[Dict[str, object]], thresholds: Dict[str, float]) -> str:
    by_name = {row["strategy"]: row for row in rows}
    single = by_name["cnn_single_window"]
    all_voting = by_name["cnn_all_voting"]
    lines = [
        "# Adaptive Re-diagnosis Pilot",
        "",
        "Dynamic Router was not run. Only the trained CNN baseline checkpoint was used.",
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
            "| Strategy | Accuracy | Precision | Recall | F1 | Latency ms | Extra windows/sample | Voting rate | FLOPs estimate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        if "accuracy" not in row:
            continue
        lines.append(
            f"| {row['strategy']} | {row['accuracy']} | {row['precision']} | {row['recall']} | {row['f1']} | {row['latency_ms']} | {row['extra_windows_per_sample']} | {row['voting_rate']} | {row['flops_estimate']} |"
        )
    lines.extend(["", "## Random Voting Mean/Std", ""])
    for row in rows:
        if str(row["strategy"]).endswith("mean_std"):
            lines.append(
                f"- {row['strategy']}: accuracy {row['accuracy_mean']} +/- {row['accuracy_std']}, F1 {row['f1_mean']} +/- {row['f1_std']}"
            )
    lines.extend(["", "## Judgement", ""])
    adaptive_rows = [row for row in rows if str(row["strategy"]).startswith("adaptive_")]
    for row in adaptive_rows:
        suffix = str(row["strategy"]).replace("adaptive_", "")
        random_summary = by_name[f"random_{suffix}_mean_std"]
        improves_single = float(row["accuracy"]) > float(single["accuracy"]) or float(row["f1"]) > float(single["f1"])
        saves_vs_all = float(row["extra_windows_per_sample"]) < float(all_voting["extra_windows_per_sample"])
        beats_random = float(row["accuracy"]) > float(random_summary["accuracy_mean"]) or float(row["f1"]) > float(random_summary["f1_mean"])
        lines.append(f"- {row['strategy']}: improves_single={improves_single}, saves_vs_all={saves_vs_all}, beats_random_mean={beats_random}")
    if not any(adaptive_beats_random(row, by_name) for row in adaptive_rows):
        lines.append("")
        lines.append("Stop condition: Adaptive voting did not outperform random voting on this pilot; this direction is not supported yet.")
    lines.append("")
    return "\n".join(lines)


def adaptive_beats_random(row: Dict[str, object], by_name: Dict[str, Dict[str, object]]) -> bool:
    suffix = str(row["strategy"]).replace("adaptive_", "")
    random_summary = by_name[f"random_{suffix}_mean_std"]
    return float(row["accuracy"]) > float(random_summary["accuracy_mean"]) or float(row["f1"]) > float(random_summary["f1_mean"])


if __name__ == "__main__":
    print(json.dumps(run_adaptive_rediagnosis(), indent=2))
