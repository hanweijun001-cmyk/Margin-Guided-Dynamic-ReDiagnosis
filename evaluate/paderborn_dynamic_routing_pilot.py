"""Offline Paderborn CNN->ResNet dynamic routing pilot.

This script uses existing checkpoints only. It does not train models or change
the CNN/ResNet architectures.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate.metrics import classification_metrics
from evaluate.paderborn_baseline_sanity import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    RAW_DIR,
    WINDOW_LENGTH,
    PaderbornWindowDataset,
    Sample,
    load_vibration_signal,
    make_windows,
    select_device,
)
from models.cnn import CNN1D
from models.resnet1d import ResNet1D


OUTPUT_ROOT = Path("results/paderborn/dynamic_routing_pilot")
BATCH_SIZE = 256
DEVICE = select_device("cuda")
ROUTING_FRACTIONS = [0.10, 0.20, 0.30, 0.50]
RANDOM_REPEATS = 5
RANDOM_SEED = 42


SPLIT_CONFIGS = [
    {
        "name": "in_condition",
        "splits_dir": Path("data/paderborn/splits/in_condition"),
        "cnn_checkpoint": Path("results/paderborn/baseline_formal/in_condition/cnn/best_checkpoint.pt"),
        "resnet_checkpoint": Path("results/paderborn/baseline_formal/in_condition/resnet1d/best_checkpoint.pt"),
        "baseline_metrics": Path("results/paderborn/baseline_formal/in_condition/metrics.csv"),
    },
    {
        "name": "cross_condition",
        "splits_dir": Path("data/paderborn/splits/cross_condition"),
        "cnn_checkpoint": Path("results/paderborn/baseline_formal/cross_condition/cnn/best_checkpoint.pt"),
        "resnet_checkpoint": Path("results/paderborn/baseline_formal/cross_condition/resnet1d/best_checkpoint.pt"),
        "baseline_metrics": Path("results/paderborn/baseline_formal/cross_condition/metrics.csv"),
    },
]


def main() -> None:
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    results = []
    for config in SPLIT_CONFIGS:
        results.append(run_split(config))
    print(json.dumps({"output_root": str(OUTPUT_ROOT), "splits": results}, indent=2))


def run_split(config: Dict[str, object]) -> Dict[str, object]:
    name = str(config["name"])
    output_dir = OUTPUT_ROOT / name
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline = read_baseline_metrics(Path(config["baseline_metrics"]))

    cnn = CNN1D(num_classes=len(CLASS_NAMES)).to(DEVICE)
    resnet = ResNet1D(num_classes=len(CLASS_NAMES)).to(DEVICE)
    cnn.load_state_dict(torch.load(config["cnn_checkpoint"], map_location=DEVICE)["model_state_dict"])
    resnet.load_state_dict(torch.load(config["resnet_checkpoint"], map_location=DEVICE)["model_state_dict"])
    cnn.eval()
    resnet.eval()

    val_samples, _ = build_samples(Path(config["splits_dir"]) / "validation_files.csv")
    test_samples, test_meta = build_samples(Path(config["splits_dir"]) / "test_files.csv")
    y_true = np.asarray([sample.label for sample in test_samples], dtype=np.int64)

    val_cnn_probs = predict_probs(cnn, val_samples)
    test_cnn_probs = predict_probs(cnn, test_samples)
    test_resnet_probs = predict_probs(resnet, test_samples)

    val_margin = probability_margin(val_cnn_probs)
    test_margin = probability_margin(test_cnn_probs)
    cnn_pred = test_cnn_probs.argmax(axis=1)
    resnet_pred = test_resnet_probs.argmax(axis=1)

    cnn_metrics = make_row("cnn_only", y_true, cnn_pred, baseline["cnn"]["latency_ms"], baseline["cnn"]["flops"], 0.0, baseline)
    resnet_metrics = make_row("resnet1d_only", y_true, resnet_pred, baseline["resnet1d"]["latency_ms"], baseline["resnet1d"]["flops"], 1.0, baseline)
    rows = [cnn_metrics, resnet_metrics]
    routed_rows = []
    random_summary: Dict[str, Dict[str, float]] = {}

    rng = np.random.default_rng(RANDOM_SEED)
    for fraction in ROUTING_FRACTIONS:
        threshold = float(np.quantile(val_margin, fraction))
        route_mask = test_margin <= threshold
        dynamic_pred = np.where(route_mask, resnet_pred, cnn_pred)
        actual_rate = float(np.mean(route_mask))
        tag = f"dynamic_margin_top{int(fraction * 100)}"
        rows.append(
            make_row(
                tag,
                y_true,
                dynamic_pred,
                dynamic_latency(baseline, actual_rate),
                dynamic_flops(baseline, actual_rate),
                actual_rate,
                baseline,
                threshold=threshold,
                target_routing_rate=fraction,
            )
        )
        for index, routed in enumerate(route_mask):
            if routed:
                routed_rows.append(
                    {
                        "method": tag,
                        "sample_index": index,
                        "source_file": test_meta[index]["source_file"],
                        "margin": float(test_margin[index]),
                        "threshold": threshold,
                        "ground_truth_label": CLASS_NAMES[int(y_true[index])],
                        "cnn_predicted_label": CLASS_NAMES[int(cnn_pred[index])],
                        "resnet_predicted_label": CLASS_NAMES[int(resnet_pred[index])],
                        "cnn_correct": bool(cnn_pred[index] == y_true[index]),
                        "resnet_correct": bool(resnet_pred[index] == y_true[index]),
                    }
                )

        random_rows = []
        route_count = int(np.sum(route_mask))
        for repeat in range(RANDOM_REPEATS):
            random_mask = np.zeros(len(y_true), dtype=bool)
            if route_count > 0:
                random_mask[rng.choice(len(y_true), size=route_count, replace=False)] = True
            random_pred = np.where(random_mask, resnet_pred, cnn_pred)
            random_rows.append(
                make_row(
                    f"random_top{int(fraction * 100)}_repeat{repeat + 1}",
                    y_true,
                    random_pred,
                    dynamic_latency(baseline, actual_rate),
                    dynamic_flops(baseline, actual_rate),
                    actual_rate,
                    baseline,
                    target_routing_rate=fraction,
                )
            )
        random_summary[f"top{int(fraction * 100)}"] = summarize_random(random_rows)
        rows.append(random_summary_row(f"random_top{int(fraction * 100)}", random_rows, baseline, actual_rate, fraction))

    summary = routing_summary(rows, random_summary)
    write_csv(rows, output_dir / "metrics.csv")
    write_csv(routed_rows, output_dir / "routed_samples.csv")
    metrics_json = {
        "split": name,
        "routing_signal": "negative_probability_margin",
        "threshold_source": "validation margin quantile",
        "rows": rows,
        "random_summary": random_summary,
        "baseline": baseline,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")
    (output_dir / "routing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_comparison(name, rows, random_summary, output_dir / "comparison.md")
    plot_accuracy_latency(rows, output_dir / "accuracy_latency_plot.png")
    plot_f1_latency(rows, output_dir / "f1_latency_plot.png")
    plot_rate_metric(rows, "accuracy", output_dir / "routing_rate_vs_accuracy.png")
    plot_rate_metric(rows, "f1", output_dir / "routing_rate_vs_f1.png")
    plot_dynamic_vs_random(rows, random_summary, output_dir / "dynamic_vs_random.png")
    return {"name": name, "output_dir": str(output_dir), "best_dynamic": best_dynamic_row(rows)}


def build_samples(split_file: Path) -> Tuple[List[Sample], List[Dict[str, str]]]:
    samples: List[Sample] = []
    metadata: List[Dict[str, str]] = []
    for row in csv.DictReader(split_file.open(newline="", encoding="utf-8")):
        rel_path = row["relative_path"].replace("\\", "/")
        label = CLASS_TO_INDEX[row["class_label"]]
        signal = load_vibration_signal(RAW_DIR / rel_path)
        for window_id, window in enumerate(make_windows(signal, WINDOW_LENGTH)):
            samples.append(Sample(window, label))
            metadata.append(
                {
                    "source_file": rel_path,
                    "condition_code": row["condition_code"],
                    "bearing_code": row["bearing_code"],
                    "class_label": row["class_label"],
                    "window_id": str(window_id),
                }
            )
    return samples, metadata


def predict_probs(model: torch.nn.Module, samples: List[Sample]) -> np.ndarray:
    loader = DataLoader(PaderbornWindowDataset(samples), batch_size=BATCH_SIZE, shuffle=False)
    probs = []
    with torch.no_grad():
        for x, _ in loader:
            logits = model(x.to(DEVICE))
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def probability_margin(probs: np.ndarray) -> np.ndarray:
    sorted_probs = np.sort(probs, axis=1)
    return sorted_probs[:, -1] - sorted_probs[:, -2]


def read_baseline_metrics(path: Path) -> Dict[str, Dict[str, float]]:
    result = {}
    for row in csv.DictReader(path.open(newline="", encoding="utf-8")):
        result[row["model"]] = {
            "accuracy": float(row["test_accuracy"]),
            "precision": float(row["precision"]),
            "recall": float(row["recall"]),
            "f1": float(row["f1"]),
            "latency_ms": float(row["latency_ms"]),
            "flops": float(row["flops"]),
            "params": float(row["params"]),
        }
    return result


def make_row(
    method: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    latency_ms: float,
    flops: float,
    routing_rate: float,
    baseline: Dict[str, Dict[str, float]],
    threshold: float | None = None,
    target_routing_rate: float | None = None,
) -> Dict[str, object]:
    metrics = classification_metrics(y_true, y_pred)
    return {
        "method": method,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "average_latency_ms": float(latency_ms),
        "average_flops": float(flops),
        "routing_rate": float(routing_rate),
        "resnet_usage_rate": float(routing_rate),
        "cnn_only_gap_accuracy": float(metrics["accuracy"] - baseline["cnn"]["accuracy"]),
        "cnn_only_gap_f1": float(metrics["f1"] - baseline["cnn"]["f1"]),
        "resnet_only_gap_accuracy": float(metrics["accuracy"] - baseline["resnet1d"]["accuracy"]),
        "resnet_only_gap_f1": float(metrics["f1"] - baseline["resnet1d"]["f1"]),
        "threshold": "" if threshold is None else float(threshold),
        "target_routing_rate": "" if target_routing_rate is None else float(target_routing_rate),
        "random_accuracy_mean": "",
        "random_accuracy_std": "",
        "random_f1_mean": "",
        "random_f1_std": "",
        "dynamic_vs_random_accuracy_gap": "",
        "dynamic_vs_random_f1_gap": "",
    }


def dynamic_latency(baseline: Dict[str, Dict[str, float]], routing_rate: float) -> float:
    return float(baseline["cnn"]["latency_ms"] + routing_rate * baseline["resnet1d"]["latency_ms"])


def dynamic_flops(baseline: Dict[str, Dict[str, float]], routing_rate: float) -> float:
    return float(baseline["cnn"]["flops"] + routing_rate * baseline["resnet1d"]["flops"])


def summarize_random(rows: List[Dict[str, object]]) -> Dict[str, float]:
    accuracy = np.asarray([float(row["accuracy"]) for row in rows])
    f1 = np.asarray([float(row["f1"]) for row in rows])
    return {
        "accuracy_mean": float(np.mean(accuracy)),
        "accuracy_std": float(np.std(accuracy)),
        "f1_mean": float(np.mean(f1)),
        "f1_std": float(np.std(f1)),
    }


def random_summary_row(
    method: str,
    rows: List[Dict[str, object]],
    baseline: Dict[str, Dict[str, float]],
    routing_rate: float,
    target_routing_rate: float,
) -> Dict[str, object]:
    summary = summarize_random(rows)
    return {
        "method": method,
        "accuracy": summary["accuracy_mean"],
        "precision": "",
        "recall": "",
        "f1": summary["f1_mean"],
        "average_latency_ms": dynamic_latency(baseline, routing_rate),
        "average_flops": dynamic_flops(baseline, routing_rate),
        "routing_rate": routing_rate,
        "resnet_usage_rate": routing_rate,
        "cnn_only_gap_accuracy": summary["accuracy_mean"] - baseline["cnn"]["accuracy"],
        "cnn_only_gap_f1": summary["f1_mean"] - baseline["cnn"]["f1"],
        "resnet_only_gap_accuracy": summary["accuracy_mean"] - baseline["resnet1d"]["accuracy"],
        "resnet_only_gap_f1": summary["f1_mean"] - baseline["resnet1d"]["f1"],
        "threshold": "",
        "target_routing_rate": target_routing_rate,
        "random_accuracy_mean": summary["accuracy_mean"],
        "random_accuracy_std": summary["accuracy_std"],
        "random_f1_mean": summary["f1_mean"],
        "random_f1_std": summary["f1_std"],
        "dynamic_vs_random_accuracy_gap": "",
        "dynamic_vs_random_f1_gap": "",
    }


def routing_summary(rows: List[Dict[str, object]], random_summary: Dict[str, Dict[str, float]]) -> Dict[str, object]:
    dynamic = [row for row in rows if str(row["method"]).startswith("dynamic")]
    for row in dynamic:
        key = "top" + str(int(float(row["target_routing_rate"]) * 100))
        row["random_accuracy_mean"] = random_summary[key]["accuracy_mean"]
        row["random_accuracy_std"] = random_summary[key]["accuracy_std"]
        row["random_f1_mean"] = random_summary[key]["f1_mean"]
        row["random_f1_std"] = random_summary[key]["f1_std"]
        row["dynamic_vs_random_accuracy_gap"] = float(row["accuracy"]) - random_summary[key]["accuracy_mean"]
        row["dynamic_vs_random_f1_gap"] = float(row["f1"]) - random_summary[key]["f1_mean"]
    return {
        "best_dynamic_by_accuracy": best_dynamic_row(rows, metric="accuracy"),
        "best_dynamic_by_f1": best_dynamic_row(rows, metric="f1"),
        "random_summary": random_summary,
    }


def best_dynamic_row(rows: List[Dict[str, object]], metric: str = "f1") -> Dict[str, object]:
    dynamic = [row for row in rows if str(row["method"]).startswith("dynamic")]
    return max(dynamic, key=lambda row: float(row[metric])) if dynamic else {}


def write_comparison(name: str, rows: List[Dict[str, object]], random_summary: Dict[str, Dict[str, float]], output_path: Path) -> None:
    # Mutate dynamic rows with random gaps before writing CSV-like table.
    summary = routing_summary(rows, random_summary)
    cnn = next(row for row in rows if row["method"] == "cnn_only")
    resnet = next(row for row in rows if row["method"] == "resnet1d_only")
    dynamic = [row for row in rows if str(row["method"]).startswith("dynamic")]
    best = summary["best_dynamic_by_f1"]
    dynamic_beats_cnn = any(float(row["f1"]) > float(cnn["f1"]) for row in dynamic)
    best_close_to_resnet = float(best["f1"]) >= float(resnet["f1"]) - 0.03 if best else False
    cheaper_than_resnet = float(best["average_flops"]) < float(resnet["average_flops"]) and float(best["average_latency_ms"]) < float(resnet["average_latency_ms"]) if best else False
    beats_random = any(float(row["dynamic_vs_random_f1_gap"]) > 0 for row in dynamic)
    effective = dynamic_beats_cnn and beats_random and cheaper_than_resnet
    lines = [
        f"# Paderborn Dynamic Routing Pilot: {name}",
        "",
        "Offline CNN->ResNet routing only. No training, Dynamic Router module, adaptive inference implementation, repeat=3, or method changes were run.",
        "",
        "## Metrics",
        "",
        "| Method | Acc | F1 | Latency ms | FLOPs | Routing rate | CNN gap F1 | ResNet gap F1 | Dyn-random F1 gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        gap = row["dynamic_vs_random_f1_gap"] if row["dynamic_vs_random_f1_gap"] != "" else ""
        gap_text = "" if gap == "" else f"{float(gap):.6f}"
        lines.append(
            f"| {row['method']} | {float(row['accuracy']):.6f} | {float(row['f1']):.6f} | "
            f"{float(row['average_latency_ms']):.6f} | {float(row['average_flops']):.0f} | "
            f"{float(row['routing_rate']):.6f} | {float(row['cnn_only_gap_f1']):.6f} | "
            f"{float(row['resnet_only_gap_f1']):.6f} | {gap_text} |"
        )
    lines.extend(
        [
            "",
            "## Judgement",
            "",
            f"- Dynamic improves over CNN only: `{dynamic_beats_cnn}`",
            f"- Dynamic gets close to ResNet1D only within 0.03 F1: `{best_close_to_resnet}`",
            f"- Dynamic is cheaper than ResNet1D only: `{cheaper_than_resnet}`",
            f"- Dynamic beats random routing for at least one rate: `{beats_random}`",
            f"- Best routing rate by F1: `{best.get('method', 'none')}`",
            f"- Pilot effective under success criteria: `{effective}`",
        ]
    )
    if not effective:
        lines.append("- Margin-based dynamic routing is not effective under current setting.")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_csv(rows: List[Dict[str, object]], output_path: Path) -> None:
    if not rows:
        return
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_accuracy_latency(rows: List[Dict[str, object]], output_path: Path) -> None:
    plot_metric_latency(rows, "accuracy", "Accuracy", output_path)


def plot_f1_latency(rows: List[Dict[str, object]], output_path: Path) -> None:
    plot_metric_latency(rows, "f1", "F1", output_path)


def plot_metric_latency(rows: List[Dict[str, object]], metric: str, ylabel: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for row in rows:
        if str(row["method"]).startswith("random"):
            continue
        ax.scatter(float(row["average_latency_ms"]), float(row[metric]), label=row["method"])
        ax.annotate(row["method"], (float(row["average_latency_ms"]), float(row[metric])), xytext=(5, 5), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Average latency (ms/sample)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_rate_metric(rows: List[Dict[str, object]], metric: str, output_path: Path) -> None:
    dynamic = [row for row in rows if str(row["method"]).startswith("dynamic")]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([float(row["routing_rate"]) for row in dynamic], [float(row[metric]) for row in dynamic], marker="o", label="dynamic")
    ax.axhline(float(next(row for row in rows if row["method"] == "cnn_only")[metric]), linestyle="--", label="cnn only")
    ax.axhline(float(next(row for row in rows if row["method"] == "resnet1d_only")[metric]), linestyle="--", label="resnet only")
    ax.set_xlabel("Routing rate")
    ax.set_ylabel(metric)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_dynamic_vs_random(rows: List[Dict[str, object]], random_summary: Dict[str, Dict[str, float]], output_path: Path) -> None:
    dynamic = [row for row in rows if str(row["method"]).startswith("dynamic")]
    rates = [float(row["routing_rate"]) for row in dynamic]
    dyn_f1 = [float(row["f1"]) for row in dynamic]
    random_f1 = [random_summary["top" + str(int(float(row["target_routing_rate"]) * 100))]["f1_mean"] for row in dynamic]
    random_std = [random_summary["top" + str(int(float(row["target_routing_rate"]) * 100))]["f1_std"] for row in dynamic]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(rates, dyn_f1, marker="o", label="dynamic")
    ax.errorbar(rates, random_f1, yerr=random_std, marker="s", label="random mean/std")
    ax.set_xlabel("Routing rate")
    ax.set_ylabel("F1")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
