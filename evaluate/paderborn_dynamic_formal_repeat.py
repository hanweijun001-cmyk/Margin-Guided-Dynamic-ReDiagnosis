"""In-condition Paderborn formal dynamic routing repeat experiment.

This script trains fixed CNN/ResNet1D baselines for seeds 0/1/2, then performs
offline margin-guided routing with top30/top50 validation thresholds. It does
not run the Dynamic Router implementation or change model structures.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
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


OUTPUT_ROOT = Path("results/paderborn/dynamic_formal/in_condition_repeat3")
SPLITS_DIR = Path("data/paderborn/splits/in_condition")
SEEDS = [0, 1, 2]
ROUTING_FRACTIONS = [0.30, 0.50]
RANDOM_REPEATS = 5
EPOCHS = 50
BATCH_SIZE = 64
PREDICT_BATCH_SIZE = 256
LEARNING_RATE = 0.001
WINDOW_LENGTH = 2048
DEVICE_ARG = "cuda"


def main() -> None:
    device = baseline.select_device(DEVICE_ARG)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    repeat_summaries = []

    for repeat_id, seed in enumerate(SEEDS):
        repeat_dir = OUTPUT_ROOT / f"repeat_{repeat_id}"
        repeat_dir.mkdir(parents=True, exist_ok=True)
        rows = run_repeat(repeat_id, seed, repeat_dir, device)
        all_rows.extend(rows)
        repeat_summaries.append({"repeat": repeat_id, "seed": seed, "rows": rows})

    write_csv(all_rows, OUTPUT_ROOT / "metrics_all.csv")
    mean_std_rows = aggregate_rows(all_rows)
    write_csv(mean_std_rows, OUTPUT_ROOT / "metrics_mean_std.csv")
    (OUTPUT_ROOT / "metrics_all.json").write_text(json.dumps(repeat_summaries, indent=2), encoding="utf-8")
    write_comparison(all_rows, mean_std_rows, OUTPUT_ROOT / "comparison.md")
    plot_metric_flops(mean_std_rows, "accuracy", OUTPUT_ROOT / "accuracy_flops_plot.png")
    plot_metric_flops(mean_std_rows, "f1", OUTPUT_ROOT / "f1_flops_plot.png")
    plot_routing_rate_vs_f1(mean_std_rows, OUTPUT_ROOT / "routing_rate_vs_f1.png")
    plot_dynamic_vs_random(mean_std_rows, OUTPUT_ROOT / "dynamic_vs_random.png")
    print(json.dumps({"output_root": str(OUTPUT_ROOT), "repeats": repeat_summaries}, indent=2))


def run_repeat(repeat_id: int, seed: int, repeat_dir: Path, device: torch.device) -> List[Dict[str, object]]:
    set_seed(seed)
    configure_baseline_globals(device)

    split_rows = {split: read_split_rows(SPLITS_DIR / f"{split}_files.csv") for split in ("train", "validation", "test")}
    datasets, data_report = baseline.build_datasets(split_rows)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=BATCH_SIZE, shuffle=True, generator=generator),
        "validation": DataLoader(datasets["validation"], batch_size=BATCH_SIZE, shuffle=False),
        "test": DataLoader(datasets["test"], batch_size=BATCH_SIZE, shuffle=False),
    }

    protocol = {
        "stage": "Paderborn in-condition formal dynamic repeat",
        "split": "in_condition",
        "repeat": repeat_id,
        "seed": seed,
        "splits_dir": str(SPLITS_DIR),
        "models": ["cnn", "resnet1d"],
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "window_length": WINDOW_LENGTH,
        "window_stride": WINDOW_LENGTH,
        "device": str(device),
        "dynamic_router_run": False,
        "adaptive_inference_run": False,
        "excluded_relative_path": baseline.EXCLUDED_RELATIVE_PATH,
        "routing_signal": "probability_margin",
        "routing_rates": ROUTING_FRACTIONS,
        "random_repeats": RANDOM_REPEATS,
        "data_report": data_report,
    }
    (repeat_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    train_results = load_existing_train_results(repeat_dir)
    if not train_results:
        train_results = []
        for name, model in (
            ("cnn", CNN1D(num_classes=len(baseline.CLASS_NAMES))),
            ("resnet1d", ResNet1D(num_classes=len(baseline.CLASS_NAMES))),
        ):
            model_dir = repeat_dir / name
            model_dir.mkdir(parents=True, exist_ok=True)
            result = baseline.train_and_evaluate(name, model.to(device), loaders, model_dir, EPOCHS)
            train_results.append(result)
            (model_dir / "test_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    baseline.write_summary_outputs(train_results, protocol, repeat_dir)
    rows = run_offline_routing(repeat_id, seed, repeat_dir, train_results, device)
    write_csv(rows, repeat_dir / "dynamic_metrics.csv")
    (repeat_dir / "dynamic_metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def load_existing_train_results(repeat_dir: Path) -> List[Dict[str, object]]:
    results = []
    for name in ("cnn", "resnet1d"):
        metrics_path = repeat_dir / name / "test_metrics.json"
        checkpoint_path = repeat_dir / name / "best_checkpoint.pt"
        if not metrics_path.exists() or not checkpoint_path.exists():
            return []
        results.append(json.loads(metrics_path.read_text(encoding="utf-8")))
    return results


def configure_baseline_globals(device: torch.device) -> None:
    baseline.BATCH_SIZE = BATCH_SIZE
    baseline.LEARNING_RATE = LEARNING_RATE
    baseline.WINDOW_LENGTH = WINDOW_LENGTH
    baseline.DEVICE = device


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_offline_routing(
    repeat_id: int,
    seed: int,
    repeat_dir: Path,
    train_results: Sequence[Dict[str, object]],
    device: torch.device,
) -> List[Dict[str, object]]:
    baseline_metrics = {row["model"]: row for row in train_results}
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
    val_margin = probability_margin(val_cnn_probs)
    test_margin = probability_margin(test_cnn_probs)
    cnn_pred = test_cnn_probs.argmax(axis=1)
    resnet_pred = test_resnet_probs.argmax(axis=1)

    rows = [
        make_metric_row(repeat_id, seed, "cnn_only", y_true, cnn_pred, 0.0, baseline_metrics, "", ""),
        make_metric_row(repeat_id, seed, "resnet1d_only", y_true, resnet_pred, 1.0, baseline_metrics, "", ""),
    ]

    rng = np.random.default_rng(seed + 1000)
    for fraction in ROUTING_FRACTIONS:
        threshold = float(np.quantile(val_margin, fraction))
        route_mask = test_margin <= threshold
        actual_rate = float(np.mean(route_mask))
        dynamic_pred = np.where(route_mask, resnet_pred, cnn_pred)
        random_rows = []
        route_count = int(route_mask.sum())
        for random_id in range(RANDOM_REPEATS):
            random_mask = np.zeros(len(y_true), dtype=bool)
            if route_count:
                random_mask[rng.choice(len(y_true), size=route_count, replace=False)] = True
            random_pred = np.where(random_mask, resnet_pred, cnn_pred)
            random_rows.append(make_metric_row(repeat_id, seed, f"random_top{int(fraction * 100)}_r{random_id + 1}", y_true, random_pred, actual_rate, baseline_metrics, "", fraction))

        random_summary = summarize_random(random_rows)
        random_row = make_random_row(repeat_id, seed, f"random_top{int(fraction * 100)}", random_summary, actual_rate, baseline_metrics, fraction)
        dynamic_row = make_metric_row(repeat_id, seed, f"dynamic_top{int(fraction * 100)}", y_true, dynamic_pred, actual_rate, baseline_metrics, threshold, fraction)
        dynamic_row["random_accuracy_mean"] = random_summary["accuracy_mean"]
        dynamic_row["random_accuracy_std"] = random_summary["accuracy_std"]
        dynamic_row["random_f1_mean"] = random_summary["f1_mean"]
        dynamic_row["random_f1_std"] = random_summary["f1_std"]
        dynamic_row["dynamic_vs_random_accuracy_improvement"] = float(dynamic_row["accuracy"] - random_summary["accuracy_mean"])
        dynamic_row["dynamic_vs_random_f1_improvement"] = float(dynamic_row["f1"] - random_summary["f1_mean"])
        rows.extend([random_row, dynamic_row])
    return rows


def build_samples(split_file: Path) -> Tuple[List[baseline.Sample], List[Dict[str, str]]]:
    samples: List[baseline.Sample] = []
    metadata: List[Dict[str, str]] = []
    for row in read_split_rows(split_file):
        rel_path = row["relative_path"].replace("\\", "/")
        if rel_path == baseline.EXCLUDED_RELATIVE_PATH:
            continue
        label = baseline.CLASS_TO_INDEX[row["class_label"]]
        signal = baseline.load_vibration_signal(baseline.RAW_DIR / rel_path)
        for window_id, window in enumerate(baseline.make_windows(signal, WINDOW_LENGTH)):
            samples.append(baseline.Sample(window, label))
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


def predict_probs(model: torch.nn.Module, samples: Sequence[baseline.Sample], device: torch.device) -> np.ndarray:
    loader = DataLoader(baseline.PaderbornWindowDataset(list(samples)), batch_size=PREDICT_BATCH_SIZE, shuffle=False)
    probs = []
    with torch.no_grad():
        for x, _ in loader:
            logits = model(x.to(device))
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def probability_margin(probs: np.ndarray) -> np.ndarray:
    sorted_probs = np.sort(probs, axis=1)
    return sorted_probs[:, -1] - sorted_probs[:, -2]


def make_metric_row(
    repeat_id: int,
    seed: int,
    method: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    routing_rate: float,
    baseline_metrics: Dict[str, Dict[str, object]],
    threshold: float | str,
    target_rate: float | str,
) -> Dict[str, object]:
    metrics = classification_metrics(y_true, y_pred)
    cnn = baseline_metrics["cnn"]
    resnet = baseline_metrics["resnet1d"]
    avg_flops = float(cnn["flops"] + routing_rate * resnet["flops"])
    avg_latency = float(cnn["latency_ms"] + routing_rate * resnet["latency_ms"])
    avg_params = float(cnn["params"] + routing_rate * resnet["params"])
    if method == "cnn_only":
        avg_flops = float(cnn["flops"])
        avg_latency = float(cnn["latency_ms"])
        avg_params = float(cnn["params"])
    elif method == "resnet1d_only":
        avg_flops = float(resnet["flops"])
        avg_latency = float(resnet["latency_ms"])
        avg_params = float(resnet["params"])
    return {
        "repeat": repeat_id,
        "seed": seed,
        "method": method,
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "routing_rate": float(routing_rate),
        "average_flops": avg_flops,
        "average_latency_ms": avg_latency,
        "average_params": avg_params,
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
    seed: int,
    method: str,
    summary: Dict[str, float],
    routing_rate: float,
    baseline_metrics: Dict[str, Dict[str, object]],
    target_rate: float,
) -> Dict[str, object]:
    cnn = baseline_metrics["cnn"]
    resnet = baseline_metrics["resnet1d"]
    return {
        "repeat": repeat_id,
        "seed": seed,
        "method": method,
        "accuracy": summary["accuracy_mean"],
        "precision": "",
        "recall": "",
        "f1": summary["f1_mean"],
        "routing_rate": float(routing_rate),
        "average_flops": float(cnn["flops"] + routing_rate * resnet["flops"]),
        "average_latency_ms": float(cnn["latency_ms"] + routing_rate * resnet["latency_ms"]),
        "average_params": float(cnn["params"] + routing_rate * resnet["params"]),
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
        "average_params",
        "cnn_gap_accuracy",
        "cnn_gap_f1",
        "resnet_gap_accuracy",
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
    order = ["cnn_only", "resnet1d_only", "random_top30", "dynamic_top30", "random_top50", "dynamic_top50"]
    return order.index(method) if method in order else len(order)


def write_comparison(all_rows: Sequence[Dict[str, object]], mean_std_rows: Sequence[Dict[str, object]], output_path: Path) -> None:
    means = {str(row["method"]): row for row in mean_std_rows}
    lines = [
        "# Paderborn In-condition Formal Dynamic Repeat=3",
        "",
        "Dynamic Router and adaptive inference were not run. Routing is offline margin-guided inference using validation margin quantiles.",
        "",
        "## Protocol",
        "",
        f"- split: `in_condition`",
        f"- seeds: `{SEEDS}`",
        f"- epochs: `{EPOCHS}`",
        f"- batch_size: `{BATCH_SIZE}`",
        f"- learning_rate: `{LEARNING_RATE}`",
        f"- window_length: `{WINDOW_LENGTH}`",
        f"- device: `{DEVICE_ARG}`",
        f"- routing_rates: `top30`, `top50`",
        f"- random repeats per seed: `{RANDOM_REPEATS}`",
        "",
        "## Mean +/- Std",
        "",
        "| Method | Accuracy | F1 | Routing rate | FLOPs | Latency ms/sample | CNN F1 gap | ResNet F1 gap | Dynamic vs random F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ["cnn_only", "resnet1d_only", "random_top30", "dynamic_top30", "random_top50", "dynamic_top50"]:
        row = means[method]
        lines.append(
            f"| {method} | {fmt_pair(row, 'accuracy')} | {fmt_pair(row, 'f1')} | "
            f"{fmt_pair(row, 'routing_rate')} | {fmt_pair(row, 'average_flops')} | "
            f"{fmt_pair(row, 'average_latency_ms')} | {fmt_pair(row, 'cnn_gap_f1')} | "
            f"{fmt_pair(row, 'resnet_gap_f1')} | {fmt_pair(row, 'dynamic_vs_random_f1_improvement')} |"
        )
    top30_stable_cnn = all(float(row["cnn_gap_f1"]) > 0 for row in all_rows if row["method"] == "dynamic_top30")
    top30_stable_random = all(float(row["dynamic_vs_random_f1_improvement"]) > 0 for row in all_rows if row["method"] == "dynamic_top30")
    top50_close = float(means["dynamic_top50"]["resnet_gap_f1_mean"]) >= -0.01
    top50_lower_flops = float(means["dynamic_top50"]["average_flops_mean"]) < float(means["resnet1d_only"]["average_flops_mean"])
    top30_latency_adv = float(means["dynamic_top30"]["average_latency_ms_mean"]) < float(means["resnet1d_only"]["average_latency_ms_mean"])
    top50_latency_adv = float(means["dynamic_top50"]["average_latency_ms_mean"]) < float(means["resnet1d_only"]["average_latency_ms_mean"])
    recommended = "top50" if top50_close and top50_lower_flops else "top30"
    lines.extend(
        [
            "",
            "## Judgement",
            "",
            f"1. Dynamic top30 stable above CNN only: `{top30_stable_cnn}`.",
            f"2. Dynamic top30 stable above matched random top30: `{top30_stable_random}`.",
            f"3. Dynamic top50 close to ResNet1D only by mean F1 gap >= -0.01: `{top50_close}`.",
            f"4. Dynamic top50 lower FLOPs than ResNet1D only: `{top50_lower_flops}`.",
            f"5. Latency advantage: top30 `{top30_latency_adv}`, top50 `{top50_latency_adv}`. If false, this should not be claimed as a latency win.",
            f"6. Recommended main setting: `{recommended}` based on repeat mean F1 and FLOPs tradeoff.",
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
    fig, ax = plt.subplots(figsize=(7, 4))
    for row in rows:
        method = str(row["method"])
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
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_routing_rate_vs_f1(rows: Sequence[Dict[str, object]], output_path: Path) -> None:
    selected = [row for row in rows if str(row["method"]).startswith("dynamic")]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(
        [float(row["routing_rate_mean"]) for row in selected],
        [float(row["f1_mean"]) for row in selected],
        yerr=[float(row["f1_std"]) for row in selected],
        fmt="o-",
        capsize=3,
    )
    ax.set_xlabel("Routing rate")
    ax.set_ylabel("F1")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_dynamic_vs_random(rows: Sequence[Dict[str, object]], output_path: Path) -> None:
    methods = ["top30", "top50"]
    dynamic = {str(row["method"]): row for row in rows}
    x = np.arange(len(methods))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - width / 2, [float(dynamic[f"dynamic_{m}"]["f1_mean"]) for m in methods], width, label="Dynamic")
    ax.bar(x + width / 2, [float(dynamic[f"random_{m}"]["f1_mean"]) for m in methods], width, label="Random")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("F1")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def read_split_rows(path: Path) -> List[Dict[str, str]]:
    return list(csv.DictReader(path.open(newline="", encoding="utf-8")))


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
