"""Difficulty signal analysis for Paderborn CNN checkpoints.

This script performs offline CNN uncertainty analysis only. It does not run
Dynamic Router, adaptive inference, or any training.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate.paderborn_baseline_sanity import (
    CLASS_NAMES,
    DEVICE,
    PaderbornWindowDataset,
    Sample,
    load_vibration_signal,
    make_windows,
    select_device,
)
from models.cnn import CNN1D


RAW_DIR = Path("data/paderborn/raw")
OUTPUT_ROOT = Path("results/paderborn/difficulty_analysis")
WINDOW_LENGTH = 2048
BATCH_SIZE = 256
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}


def main() -> None:
    global DEVICE
    DEVICE = select_device("cuda")
    configs = [
        {
            "name": "in_condition",
            "split_file": Path("data/paderborn/splits/in_condition/test_files.csv"),
            "checkpoint": Path("results/paderborn/baseline_formal/in_condition/cnn/best_checkpoint.pt"),
            "output_dir": OUTPUT_ROOT / "in_condition",
        },
        {
            "name": "cross_condition",
            "split_file": Path("data/paderborn/splits/cross_condition/test_files.csv"),
            "checkpoint": Path("results/paderborn/baseline_formal/cross_condition/cnn/best_checkpoint.pt"),
            "output_dir": OUTPUT_ROOT / "cross_condition",
        },
    ]
    results = []
    for config in configs:
        results.append(analyze_split(**config))
    write_overall_summary(results, OUTPUT_ROOT / "summary.md")
    print(json.dumps({"output_root": str(OUTPUT_ROOT), "splits": results}, indent=2))


def analyze_split(name: str, split_file: Path, checkpoint: Path, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(split_file.open(newline="", encoding="utf-8")))
    samples, metadata = build_samples(rows)
    dataset = PaderbornWindowDataset(samples)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = CNN1D(num_classes=len(CLASS_NAMES)).to(DEVICE)
    state = torch.load(checkpoint, map_location=DEVICE)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    probabilities, predicted = predict_probabilities(model, loader)
    labels = np.asarray([sample.label for sample in samples], dtype=np.int64)
    correct = predicted == labels
    entropy = -np.sum(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0)), axis=1)
    sorted_probs = np.sort(probabilities, axis=1)
    max_confidence = sorted_probs[:, -1]
    margin = sorted_probs[:, -1] - sorted_probs[:, -2]

    sample_rows = []
    for index, meta in enumerate(metadata):
        sample_rows.append(
            {
                "sample_index": index,
                "entropy": float(entropy[index]),
                "max_confidence": float(max_confidence[index]),
                "margin": float(margin[index]),
                "predicted_label": CLASS_NAMES[int(predicted[index])],
                "ground_truth_label": CLASS_NAMES[int(labels[index])],
                "correct": bool(correct[index]),
                "wrong": bool(not correct[index]),
                "source_file": meta["source_file"],
                "condition_code": meta["condition_code"],
                "bearing_code": meta["bearing_code"],
                "class_label": meta["class_label"],
            }
        )
    write_csv(sample_rows, output_dir / "sample_difficulty.csv")

    summary = summarize(name, entropy, max_confidence, margin, correct)
    auc = difficulty_auc(entropy, max_confidence, margin, correct)
    top_rates = top_difficulty_error_rates(entropy, max_confidence, margin, correct)
    summary["auc"] = auc
    summary["top_difficulty_error_rates"] = top_rates
    summary["checkpoint"] = str(checkpoint)
    summary["split_file"] = str(split_file)
    summary["samples"] = int(len(samples))
    summary["overall_error_rate"] = float(np.mean(~correct))
    (output_dir / "difficulty_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "difficulty_auc.json").write_text(json.dumps({"auc": auc, "top_difficulty_error_rates": top_rates}, indent=2), encoding="utf-8")

    plot_correct_wrong(entropy, correct, "Entropy", output_dir / "entropy_correct_vs_wrong.png")
    plot_correct_wrong(max_confidence, correct, "Max confidence", output_dir / "confidence_correct_vs_wrong.png")
    plot_correct_wrong(margin, correct, "Probability margin", output_dir / "margin_correct_vs_wrong.png")
    plot_histogram(entropy, "Entropy", output_dir / "entropy_histogram.png")
    plot_histogram(max_confidence, "Max confidence", output_dir / "confidence_histogram.png")
    plot_histogram(margin, "Probability margin", output_dir / "margin_histogram.png")

    write_split_report(name, summary, output_dir / "difficulty_analysis.md")
    return {
        "name": name,
        "output_dir": str(output_dir),
        "samples": int(len(samples)),
        "overall_error_rate": summary["overall_error_rate"],
        "auc": auc,
        "top_difficulty_error_rates": top_rates,
        "signal_judgement": signal_judgement(summary),
    }


def build_samples(rows: List[Dict[str, str]]) -> Tuple[List[Sample], List[Dict[str, str]]]:
    samples: List[Sample] = []
    metadata: List[Dict[str, str]] = []
    for row in rows:
        rel_path = row["relative_path"].replace("\\", "/")
        label = CLASS_TO_INDEX[row["class_label"]]
        signal = load_vibration_signal(RAW_DIR / rel_path)
        windows = make_windows(signal, WINDOW_LENGTH)
        for window_id, window in enumerate(windows):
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


def predict_probabilities(model: CNN1D, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
    probs = []
    preds = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(DEVICE)
            logits = model(x)
            prob = torch.softmax(logits, dim=1)
            probs.append(prob.cpu().numpy())
            preds.append(prob.argmax(dim=1).cpu().numpy())
    probabilities = np.concatenate(probs, axis=0)
    predicted = np.concatenate(preds, axis=0)
    return probabilities, predicted


def summarize(name: str, entropy: np.ndarray, confidence: np.ndarray, margin: np.ndarray, correct: np.ndarray) -> Dict[str, object]:
    return {
        "split": name,
        "correct_count": int(np.sum(correct)),
        "wrong_count": int(np.sum(~correct)),
        "entropy": group_stats(entropy, correct),
        "max_confidence": group_stats(confidence, correct),
        "margin": group_stats(margin, correct),
    }


def group_stats(values: np.ndarray, correct: np.ndarray) -> Dict[str, Dict[str, float]]:
    return {
        "correct": stats(values[correct]),
        "wrong": stats(values[~correct]),
    }


def stats(values: np.ndarray) -> Dict[str, float]:
    if values.size == 0:
        return {"mean": math.nan, "std": math.nan, "median": math.nan}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
    }


def difficulty_auc(entropy: np.ndarray, confidence: np.ndarray, margin: np.ndarray, correct: np.ndarray) -> Dict[str, float | None]:
    wrong = (~correct).astype(np.int64)
    if len(np.unique(wrong)) < 2:
        return {"entropy": None, "negative_confidence": None, "negative_margin": None}
    return {
        "entropy": float(roc_auc_score(wrong, entropy)),
        "negative_confidence": float(roc_auc_score(wrong, -confidence)),
        "negative_margin": float(roc_auc_score(wrong, -margin)),
    }


def top_difficulty_error_rates(entropy: np.ndarray, confidence: np.ndarray, margin: np.ndarray, correct: np.ndarray) -> Dict[str, Dict[str, float]]:
    return {
        "entropy_high": top_error_rates(entropy, correct, high=True),
        "confidence_low": top_error_rates(confidence, correct, high=False),
        "margin_low": top_error_rates(margin, correct, high=False),
    }


def top_error_rates(values: np.ndarray, correct: np.ndarray, high: bool) -> Dict[str, float]:
    order = np.argsort(values)
    if high:
        order = order[::-1]
    rates = {}
    n = len(values)
    for fraction in (0.1, 0.2, 0.3, 0.5):
        k = max(1, int(round(n * fraction)))
        selected = order[:k]
        rates[f"top_{int(fraction * 100)}pct"] = float(np.mean(~correct[selected]))
    return rates


def signal_judgement(summary: Dict[str, object]) -> Dict[str, object]:
    auc = summary["auc"]
    entropy_gap = summary["entropy"]["wrong"]["mean"] - summary["entropy"]["correct"]["mean"]
    conf_gap = summary["max_confidence"]["correct"]["mean"] - summary["max_confidence"]["wrong"]["mean"]
    margin_gap = summary["margin"]["correct"]["mean"] - summary["margin"]["wrong"]["mean"]
    return {
        "entropy_effective": bool(entropy_gap > 0 and (auc["entropy"] or 0.0) > 0.60),
        "max_confidence_effective": bool(conf_gap > 0 and (auc["negative_confidence"] or 0.0) > 0.60),
        "margin_effective": bool(margin_gap > 0 and (auc["negative_margin"] or 0.0) > 0.60),
        "best_signal": best_signal(auc),
    }


def best_signal(auc: Dict[str, float | None]) -> str:
    pairs = {key: value for key, value in auc.items() if value is not None}
    if not pairs:
        return "none"
    return max(pairs.items(), key=lambda item: item[1])[0]


def write_split_report(name: str, summary: Dict[str, object], output_path: Path) -> None:
    judgement = signal_judgement(summary)
    lines = [
        f"# Paderborn Difficulty Analysis: {name}",
        "",
        "CNN checkpoint uncertainty/confidence analysis only. Dynamic Router and adaptive inference were not run.",
        "",
        f"- Samples/windows: `{summary['samples']}`",
        f"- Overall error rate: `{summary['overall_error_rate']:.6f}`",
        "",
        "## Signal Statistics",
        "",
        "| Signal | Correct mean | Correct std | Correct median | Wrong mean | Wrong std | Wrong median | AUC for wrong |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    auc_map = {"entropy": "entropy", "max_confidence": "negative_confidence", "margin": "negative_margin"}
    for signal in ("entropy", "max_confidence", "margin"):
        correct = summary[signal]["correct"]
        wrong = summary[signal]["wrong"]
        auc_value = summary["auc"][auc_map[signal]]
        lines.append(
            f"| {signal} | {correct['mean']:.6f} | {correct['std']:.6f} | {correct['median']:.6f} | "
            f"{wrong['mean']:.6f} | {wrong['std']:.6f} | {wrong['median']:.6f} | {auc_value:.6f} |"
        )
    lines.extend(["", "## Top Difficulty Error Rates", ""])
    for signal, rates in summary["top_difficulty_error_rates"].items():
        lines.append(f"### {signal}")
        for key, value in rates.items():
            lines.append(f"- {key}: `{value:.6f}`")
        lines.append("")
    lines.extend(
        [
            "## Judgement",
            "",
            f"- Entropy effective: `{judgement['entropy_effective']}`",
            f"- Max confidence effective: `{judgement['max_confidence_effective']}`",
            f"- Margin effective: `{judgement['margin_effective']}`",
            f"- Best signal: `{judgement['best_signal']}`",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_overall_summary(results: List[Dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_by_split = {item["name"]: item["signal_judgement"]["best_signal"] for item in results}
    avg_auc: Dict[str, float] = {}
    for signal in ("entropy", "negative_confidence", "negative_margin"):
        values = [item["auc"][signal] for item in results if item["auc"][signal] is not None]
        avg_auc[signal] = float(np.mean(values)) if values else float("nan")
    best_overall = max(avg_auc.items(), key=lambda item: item[1])[0]
    all_auc_close = all(value < 0.60 for value in avg_auc.values())
    top_rates_useful = any(
        any(rate > item["overall_error_rate"] + 0.05 for rate in rates.values())
        for item in results
        for rates in item["top_difficulty_error_rates"].values()
    )
    recommend_routing = (not all_auc_close) and top_rates_useful
    lines = [
        "# Paderborn Difficulty Analysis Summary",
        "",
        "CNN uncertainty/confidence analysis only. Dynamic Router, adaptive inference, and retraining were not run.",
        "",
        "## Split Summaries",
        "",
        "| Split | Samples | Error rate | AUC entropy | AUC -confidence | AUC -margin | Best signal |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for item in results:
        lines.append(
            f"| {item['name']} | {item['samples']} | {item['overall_error_rate']:.6f} | "
            f"{item['auc']['entropy']:.6f} | {item['auc']['negative_confidence']:.6f} | "
            f"{item['auc']['negative_margin']:.6f} | {item['signal_judgement']['best_signal']} |"
        )
    lines.extend(
        [
            "",
            "## Overall Judgement",
            "",
            f"- Most effective difficulty signal: `{best_overall}`",
            f"- Recommend entering Dynamic CNN->ResNet routing: `{recommend_routing}`",
        ]
    )
    if recommend_routing:
        lines.append(f"- Recommended routing signal: `{best_overall}`")
        lines.append("- Recommended threshold strategy: start with top difficulty quantile routing on validation data, compare top 10/20/30/50%, and select the smallest routed fraction that improves validation accuracy/F1 with acceptable latency.")
    else:
        lines.append("- Difficulty signals are not reliable under current Paderborn setting; do not directly run Dynamic Router.")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- The requested question about CWRU reliability is answered by comparison to the earlier CWRU stop condition: Paderborn signals should be treated as more promising only if AUC and top-quantile error enrichment are clearly above chance in both splits.")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_csv(rows: List[Dict[str, object]], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_correct_wrong(values: np.ndarray, correct: np.ndarray, ylabel: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot([values[correct], values[~correct]], labels=["correct", "wrong"], showfliers=False)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_histogram(values: np.ndarray, xlabel: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(values, bins=50, alpha=0.85)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
