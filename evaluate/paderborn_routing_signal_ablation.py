"""In-condition routing signal ablation for Paderborn repeat=3 checkpoints.

This script performs offline inference only. It reuses existing CNN/ResNet1D
checkpoints and does not train models or run the Dynamic Router implementation.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import evaluate.paderborn_baseline_sanity as baseline
from evaluate.metrics import classification_metrics
from models.cnn import CNN1D
from models.resnet1d import ResNet1D


CHECKPOINT_ROOT = Path("results/paderborn/dynamic_formal/in_condition_repeat3")
OUTPUT_ROOT = Path("results/paderborn/routing_signal_ablation/in_condition_repeat3")
SPLITS_DIR = Path("data/paderborn/splits/in_condition")
REPEATS = [0, 1, 2]
ROUTING_FRACTIONS = [0.30, 0.50]
RANDOM_REPEATS = 5
PREDICT_BATCH_SIZE = 256
DEVICE_ARG = "cuda"
RANDOM_SEED = 2026


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = baseline.select_device(DEVICE_ARG)
    all_rows = []
    for repeat_id in REPEATS:
        rows = run_repeat(repeat_id, device)
        all_rows.extend(rows)
    write_csv(all_rows, OUTPUT_ROOT / "metrics_all.csv")
    mean_std_rows = aggregate_rows(all_rows)
    write_csv(mean_std_rows, OUTPUT_ROOT / "metrics_mean_std.csv")
    (OUTPUT_ROOT / "metrics_all.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    write_comparison(all_rows, mean_std_rows, OUTPUT_ROOT / "comparison.md")
    plot_metric_flops(mean_std_rows, "f1", OUTPUT_ROOT / "signal_ablation_f1_flops.png")
    plot_metric_flops(mean_std_rows, "accuracy", OUTPUT_ROOT / "signal_ablation_accuracy_flops.png")
    plot_signal_bar(mean_std_rows, OUTPUT_ROOT / "signal_ablation_bar.png")
    print(json.dumps({"output_root": str(OUTPUT_ROOT), "rows": mean_std_rows}, indent=2))


def run_repeat(repeat_id: int, device: torch.device) -> List[Dict[str, object]]:
    repeat_dir = CHECKPOINT_ROOT / f"repeat_{repeat_id}"
    train_metrics = read_repeat_baseline(repeat_dir)

    val_samples, _ = build_samples(SPLITS_DIR / "validation_files.csv")
    test_samples, _ = build_samples(SPLITS_DIR / "test_files.csv")
    y_true = np.asarray([sample.label for sample in test_samples], dtype=np.int64)

    cnn = CNN1D(num_classes=len(baseline.CLASS_NAMES)).to(device)
    resnet = ResNet1D(num_classes=len(baseline.CLASS_NAMES)).to(device)
    cnn.load_state_dict(torch.load(repeat_dir / "cnn" / "best_checkpoint.pt", map_location=device)["model_state_dict"])
    resnet.load_state_dict(torch.load(repeat_dir / "resnet1d" / "best_checkpoint.pt", map_location=device)["model_state_dict"])
    cnn.eval()
    resnet.eval()

    val_cnn_probs = predict_probs(cnn, val_samples, device)
    test_cnn_probs = predict_probs(cnn, test_samples, device)
    test_resnet_probs = predict_probs(resnet, test_samples, device)
    cnn_pred = test_cnn_probs.argmax(axis=1)
    resnet_pred = test_resnet_probs.argmax(axis=1)

    rows = [
        make_row(repeat_id, "cnn_only", y_true, cnn_pred, 0.0, train_metrics, "", "", ""),
        make_row(repeat_id, "resnet1d_only", y_true, resnet_pred, 1.0, train_metrics, "", "", ""),
    ]

    val_scores = difficulty_scores(val_cnn_probs)
    test_scores = difficulty_scores(test_cnn_probs)
    rng = np.random.default_rng(RANDOM_SEED + repeat_id)

    for fraction in ROUTING_FRACTIONS:
        route_counts: Dict[str, int] = {}
        signal_rows = []
        for signal_name in ("entropy", "confidence", "margin"):
            threshold = float(np.quantile(val_scores[signal_name], 1.0 - fraction))
            route_mask = test_scores[signal_name] >= threshold
            route_counts[signal_name] = int(route_mask.sum())
            y_pred = np.where(route_mask, resnet_pred, cnn_pred)
            signal_rows.append(
                make_row(
                    repeat_id,
                    f"{signal_name}_top{int(fraction * 100)}",
                    y_true,
                    y_pred,
                    float(route_mask.mean()),
                    train_metrics,
                    threshold,
                    fraction,
                    signal_name,
                )
            )

        random_count = route_counts["margin"]
        random_rows = []
        for random_id in range(RANDOM_REPEATS):
            random_mask = np.zeros(len(y_true), dtype=bool)
            if random_count:
                random_mask[rng.choice(len(y_true), size=random_count, replace=False)] = True
            random_pred = np.where(random_mask, resnet_pred, cnn_pred)
            random_rows.append(
                make_row(
                    repeat_id,
                    f"random_top{int(fraction * 100)}_r{random_id + 1}",
                    y_true,
                    random_pred,
                    float(random_count / len(y_true)),
                    train_metrics,
                    "",
                    fraction,
                    "random",
                )
            )
        random_summary = summarize_random(random_rows)
        random_row = make_random_row(repeat_id, f"random_top{int(fraction * 100)}", random_summary, float(random_count / len(y_true)), train_metrics, fraction)
        rows.append(random_row)
        for row in signal_rows:
            row["random_accuracy_mean"] = random_summary["accuracy_mean"]
            row["random_accuracy_std"] = random_summary["accuracy_std"]
            row["random_f1_mean"] = random_summary["f1_mean"]
            row["random_f1_std"] = random_summary["f1_std"]
            row["dynamic_vs_random_accuracy_improvement"] = float(row["accuracy"] - random_summary["accuracy_mean"])
            row["dynamic_vs_random_f1_improvement"] = float(row["f1"] - random_summary["f1_mean"])
            rows.append(row)
    return rows


def read_repeat_baseline(repeat_dir: Path) -> Dict[str, Dict[str, object]]:
    result = {}
    for model in ("cnn", "resnet1d"):
        path = repeat_dir / model / "test_metrics.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing repeat metrics: {path}")
        result[model] = json.loads(path.read_text(encoding="utf-8"))
    return result


def build_samples(split_file: Path) -> Tuple[List[baseline.Sample], List[Dict[str, str]]]:
    samples: List[baseline.Sample] = []
    metadata: List[Dict[str, str]] = []
    for row in csv.DictReader(split_file.open(newline="", encoding="utf-8")):
        rel_path = row["relative_path"].replace("\\", "/")
        if rel_path == baseline.EXCLUDED_RELATIVE_PATH:
            continue
        label = baseline.CLASS_TO_INDEX[row["class_label"]]
        signal = baseline.load_vibration_signal(baseline.RAW_DIR / rel_path)
        for window_id, window in enumerate(baseline.make_windows(signal, baseline.WINDOW_LENGTH)):
            samples.append(baseline.Sample(window, label))
            metadata.append({"source_file": rel_path, "window_id": str(window_id)})
    return samples, metadata


def predict_probs(model: torch.nn.Module, samples: Sequence[baseline.Sample], device: torch.device) -> np.ndarray:
    loader = DataLoader(baseline.PaderbornWindowDataset(list(samples)), batch_size=PREDICT_BATCH_SIZE, shuffle=False)
    probs = []
    with torch.no_grad():
        for x, _ in loader:
            logits = model(x.to(device))
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def difficulty_scores(probs: np.ndarray) -> Dict[str, np.ndarray]:
    sorted_probs = np.sort(probs, axis=1)
    margin = sorted_probs[:, -1] - sorted_probs[:, -2]
    confidence = sorted_probs[:, -1]
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
    return {
        "entropy": entropy,
        "confidence": -confidence,
        "margin": -margin,
    }


def make_row(
    repeat_id: int,
    method: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    routing_rate: float,
    train_metrics: Dict[str, Dict[str, object]],
    threshold: float | str,
    target_rate: float | str,
    signal: str,
) -> Dict[str, object]:
    metrics = classification_metrics(y_true, y_pred)
    cnn = train_metrics["cnn"]
    resnet = train_metrics["resnet1d"]
    if method == "cnn_only":
        average_flops = float(cnn["flops"])
        average_latency = float(cnn["latency_ms"])
    elif method == "resnet1d_only":
        average_flops = float(resnet["flops"])
        average_latency = float(resnet["latency_ms"])
    else:
        average_flops = float(cnn["flops"] + routing_rate * resnet["flops"])
        average_latency = float(cnn["latency_ms"] + routing_rate * resnet["latency_ms"])
    return {
        "repeat": repeat_id,
        "method": method,
        "signal": signal,
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "routing_rate": float(routing_rate),
        "average_flops": average_flops,
        "average_latency_ms": average_latency,
        "cnn_gap_accuracy": float(metrics["accuracy"] - cnn["test_accuracy"]),
        "cnn_gap_f1": float(metrics["f1"] - cnn["f1"]),
        "resnet_gap_accuracy": float(metrics["accuracy"] - resnet["test_accuracy"]),
        "resnet_gap_f1": float(metrics["f1"] - resnet["f1"]),
        "threshold": threshold,
        "target_routing_rate": target_rate,
        "random_accuracy_mean": "",
        "random_accuracy_std": "",
        "random_f1_mean": "",
        "random_f1_std": "",
        "dynamic_vs_random_accuracy_improvement": "",
        "dynamic_vs_random_f1_improvement": "",
    }


def make_random_row(
    repeat_id: int,
    method: str,
    summary: Dict[str, float],
    routing_rate: float,
    train_metrics: Dict[str, Dict[str, object]],
    target_rate: float,
) -> Dict[str, object]:
    cnn = train_metrics["cnn"]
    resnet = train_metrics["resnet1d"]
    return {
        "repeat": repeat_id,
        "method": method,
        "signal": "random",
        "accuracy": summary["accuracy_mean"],
        "precision": "",
        "recall": "",
        "f1": summary["f1_mean"],
        "routing_rate": float(routing_rate),
        "average_flops": float(cnn["flops"] + routing_rate * resnet["flops"]),
        "average_latency_ms": float(cnn["latency_ms"] + routing_rate * resnet["latency_ms"]),
        "cnn_gap_accuracy": float(summary["accuracy_mean"] - cnn["test_accuracy"]),
        "cnn_gap_f1": float(summary["f1_mean"] - cnn["f1"]),
        "resnet_gap_accuracy": float(summary["accuracy_mean"] - resnet["test_accuracy"]),
        "resnet_gap_f1": float(summary["f1_mean"] - resnet["f1"]),
        "threshold": "",
        "target_routing_rate": target_rate,
        "random_accuracy_mean": summary["accuracy_mean"],
        "random_accuracy_std": summary["accuracy_std"],
        "random_f1_mean": summary["f1_mean"],
        "random_f1_std": summary["f1_std"],
        "dynamic_vs_random_accuracy_improvement": "",
        "dynamic_vs_random_f1_improvement": "",
    }


def summarize_random(rows: Sequence[Dict[str, object]]) -> Dict[str, float]:
    accuracy = np.asarray([float(row["accuracy"]) for row in rows])
    f1 = np.asarray([float(row["f1"]) for row in rows])
    return {
        "accuracy_mean": float(np.mean(accuracy)),
        "accuracy_std": float(np.std(accuracy)),
        "f1_mean": float(np.mean(f1)),
        "f1_std": float(np.std(f1)),
    }


def aggregate_rows(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[str(row["method"])].append(row)
    metric_keys = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "routing_rate",
        "average_flops",
        "average_latency_ms",
        "cnn_gap_f1",
        "resnet_gap_f1",
        "dynamic_vs_random_accuracy_improvement",
        "dynamic_vs_random_f1_improvement",
    ]
    result = []
    for method, items in sorted(groups.items(), key=lambda pair: method_order(pair[0])):
        row: Dict[str, object] = {"method": method, "repeat_count": len(items)}
        for key in metric_keys:
            values = numeric_values(items, key)
            row[f"{key}_mean"] = float(np.mean(values)) if values.size else ""
            row[f"{key}_std"] = float(np.std(values, ddof=1)) if values.size > 1 else (0.0 if values.size == 1 else "")
        result.append(row)
    return result


def numeric_values(rows: Sequence[Dict[str, object]], key: str) -> np.ndarray:
    values = []
    for row in rows:
        value = row.get(key, "")
        if value == "":
            continue
        values.append(float(value))
    return np.asarray(values, dtype=float)


def method_order(method: str) -> int:
    order = [
        "cnn_only",
        "resnet1d_only",
        "random_top30",
        "entropy_top30",
        "confidence_top30",
        "margin_top30",
        "random_top50",
        "entropy_top50",
        "confidence_top50",
        "margin_top50",
    ]
    return order.index(method) if method in order else len(order)


def write_comparison(all_rows: Sequence[Dict[str, object]], mean_std_rows: Sequence[Dict[str, object]], output_path: Path) -> None:
    rows = {str(row["method"]): row for row in mean_std_rows}
    lines = [
        "# Paderborn In-condition Routing Signal Ablation",
        "",
        "Scope: offline routing only using existing repeat=3 checkpoints. No training, no architecture changes, no cross-condition dynamic run.",
        "",
        "## Protocol",
        "",
        "- split: `in_condition`",
        "- repeats: `0, 1, 2` from `results/paderborn/dynamic_formal/in_condition_repeat3/`",
        "- routing rates: `top30`, `top50`",
        "- signals: random, entropy, negative confidence, negative margin",
        "- threshold source: validation-set signal quantile",
        "",
        "## Mean +/- Std",
        "",
        "| Method | Accuracy | F1 | Routing rate | FLOPs | Latency ms/sample | Dynamic vs random F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in [
        "cnn_only",
        "resnet1d_only",
        "random_top30",
        "entropy_top30",
        "confidence_top30",
        "margin_top30",
        "random_top50",
        "entropy_top50",
        "confidence_top50",
        "margin_top50",
    ]:
        row = rows[method]
        lines.append(
            f"| {method} | {fmt_pair(row, 'accuracy')} | {fmt_pair(row, 'f1')} | "
            f"{fmt_pair(row, 'routing_rate')} | {fmt_pair(row, 'average_flops')} | "
            f"{fmt_pair(row, 'average_latency_ms')} | {fmt_pair(row, 'dynamic_vs_random_f1_improvement')} |"
        )

    def mean(method: str, key: str = "f1") -> float:
        return float(rows[method][f"{key}_mean"])

    margin_beats_entropy_top30 = mean("margin_top30") > mean("entropy_top30")
    margin_beats_conf_top30 = mean("margin_top30") > mean("confidence_top30")
    margin_beats_random_top30 = all(
        float(row["dynamic_vs_random_f1_improvement"]) > 0 for row in all_rows if row["method"] == "margin_top30"
    )
    margin_beats_entropy_top50 = mean("margin_top50") > mean("entropy_top50")
    margin_beats_conf_top50 = mean("margin_top50") > mean("confidence_top50")
    margin_beats_random_top50 = all(
        float(row["dynamic_vs_random_f1_improvement"]) > 0 for row in all_rows if row["method"] == "margin_top50"
    )
    best_top30 = max(["entropy_top30", "confidence_top30", "margin_top30"], key=mean)
    best_top50 = max(["entropy_top50", "confidence_top50", "margin_top50"], key=mean)
    lines.extend(
        [
            "",
            "## Judgement",
            "",
            f"1. Margin better than entropy: top30 `{margin_beats_entropy_top30}`, top50 `{margin_beats_entropy_top50}`.",
            f"2. Margin better than confidence: top30 `{margin_beats_conf_top30}`, top50 `{margin_beats_conf_top50}`.",
            f"3. Margin stable above random: top30 `{margin_beats_random_top30}`, top50 `{margin_beats_random_top50}`.",
            f"4. Best signal by mean F1: top30 `{best_top30}`, top50 `{best_top50}`.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def fmt_pair(row: Dict[str, object], key: str) -> str:
    mean = row.get(f"{key}_mean", "")
    std = row.get(f"{key}_std", "")
    if mean == "":
        return ""
    return f"{float(mean):.6f} +/- {float(std):.6f}"


def plot_metric_flops(rows: Sequence[Dict[str, object]], metric: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for row in rows:
        method = str(row["method"])
        if method in {"cnn_only", "resnet1d_only"} or any(method.startswith(prefix) for prefix in ("random", "entropy", "confidence", "margin")):
            ax.errorbar(
                float(row["average_flops_mean"]),
                float(row[f"{metric}_mean"]),
                xerr=float(row["average_flops_std"]),
                yerr=float(row[f"{metric}_std"]),
                fmt="o",
                capsize=3,
                label=method,
            )
    ax.set_xlabel("Average FLOPs")
    ax.set_ylabel(metric)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_signal_bar(rows: Sequence[Dict[str, object]], output_path: Path) -> None:
    lookup = {str(row["method"]): row for row in rows}
    labels = ["top30", "top50"]
    signals = ["random", "entropy", "confidence", "margin"]
    x = np.arange(len(labels))
    width = 0.18
    fig, ax = plt.subplots(figsize=(7, 4))
    for offset, signal in enumerate(signals):
        values = [float(lookup[f"{signal}_{label}"]["f1_mean"]) for label in labels]
        errors = [float(lookup[f"{signal}_{label}"]["f1_std"]) for label in labels]
        ax.bar(x + (offset - 1.5) * width, values, width, yerr=errors, capsize=3, label=signal)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("F1")
    ax.set_title("Routing signal ablation")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def write_csv(rows: Iterable[Dict[str, object]], path: Path) -> None:
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
