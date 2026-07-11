"""Cross-condition dynamic routing failure analysis for Paderborn.

This script performs offline inference and diagnostics only. It does not train
models, change model structures, or run the Dynamic Router implementation.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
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


SPLIT_DIR = Path("data/paderborn/splits/cross_condition")
CNN_CHECKPOINT = Path("results/paderborn/baseline_formal/cross_condition/cnn/best_checkpoint.pt")
RESNET_CHECKPOINT = Path("results/paderborn/baseline_formal/cross_condition/resnet1d/best_checkpoint.pt")
OUTPUT_DIR = Path("results/paderborn/dynamic_routing_pilot/cross_condition_failure_analysis")
BATCH_SIZE = 256
ROUTING_FRACTIONS = [0.10, 0.20, 0.30, 0.50]
RANDOM_REPEATS = 5
RANDOM_SEED = 42


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = select_device("cuda")

    cnn = CNN1D(num_classes=len(CLASS_NAMES)).to(device)
    resnet = ResNet1D(num_classes=len(CLASS_NAMES)).to(device)
    cnn.load_state_dict(torch.load(CNN_CHECKPOINT, map_location=device)["model_state_dict"])
    resnet.load_state_dict(torch.load(RESNET_CHECKPOINT, map_location=device)["model_state_dict"])
    cnn.eval()
    resnet.eval()

    val_samples, _ = build_samples(SPLIT_DIR / "validation_files.csv")
    test_samples, test_meta = build_samples(SPLIT_DIR / "test_files.csv")
    y_true = np.asarray([sample.label for sample in test_samples], dtype=np.int64)

    val_cnn_probs = predict_probs(cnn, val_samples, device)
    test_cnn_probs = predict_probs(cnn, test_samples, device)
    test_resnet_probs = predict_probs(resnet, test_samples, device)

    val_margin = probability_margin(val_cnn_probs)
    cnn_margin = probability_margin(test_cnn_probs)
    cnn_entropy = entropy(test_cnn_probs)
    cnn_confidence = np.max(test_cnn_probs, axis=1)
    cnn_pred = test_cnn_probs.argmax(axis=1)
    resnet_pred = test_resnet_probs.argmax(axis=1)
    cnn_correct = cnn_pred == y_true
    resnet_correct = resnet_pred == y_true
    recoverable = (~cnn_correct) & resnet_correct
    unrecoverable_wrong = (~cnn_correct) & (~resnet_correct)

    thresholds = {fraction: float(np.quantile(val_margin, fraction)) for fraction in ROUTING_FRACTIONS}
    route_masks = {fraction: cnn_margin <= threshold for fraction, threshold in thresholds.items()}

    sample_rows = sample_level_rows(
        test_meta,
        y_true,
        cnn_pred,
        resnet_pred,
        cnn_correct,
        resnet_correct,
        cnn_margin,
        cnn_entropy,
        cnn_confidence,
        route_masks,
    )
    write_csv(sample_rows, OUTPUT_DIR / "sample_level_failure.csv")
    write_csv([row for row in sample_rows if row["recoverable"]], OUTPUT_DIR / "recoverable_samples.csv")

    overlap_rows = error_overlap_rows(cnn_correct, resnet_correct)
    write_csv(overlap_rows, OUTPUT_DIR / "cnn_resnet_error_overlap.csv")

    harmful = cnn_correct & (~resnet_correct)
    hit_rows = routing_hit_rate_rows(route_masks, recoverable, harmful)
    write_csv(hit_rows, OUTPUT_DIR / "routing_hit_rate.csv")

    class_rows = class_level_rows(y_true, cnn_pred, resnet_pred, cnn_margin, recoverable)
    write_csv(class_rows, OUTPUT_DIR / "class_level_failure_analysis.csv")

    condition_rows = condition_bearing_rows(test_meta, y_true, cnn_pred, resnet_pred, cnn_margin, recoverable, route_masks[0.30])
    write_csv(condition_rows, OUTPUT_DIR / "condition_bearing_failure_analysis.csv")

    plot_recoverable_margin(cnn_margin, cnn_correct, recoverable, unrecoverable_wrong)
    plot_margin_by_error_type(cnn_margin, cnn_correct, recoverable, unrecoverable_wrong)
    plot_routing_hit_rate(hit_rows)

    summary = make_summary(
        y_true,
        cnn_pred,
        resnet_pred,
        cnn_correct,
        resnet_correct,
        recoverable,
        unrecoverable_wrong,
        cnn_margin,
        hit_rows,
        class_rows,
        condition_rows,
    )
    (OUTPUT_DIR / "failure_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(summary, hit_rows, OUTPUT_DIR / "failure_analysis.md")
    print(json.dumps({"output_dir": str(OUTPUT_DIR), "summary": summary}, indent=2))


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


def predict_probs(model: torch.nn.Module, samples: Sequence[Sample], device: torch.device) -> np.ndarray:
    loader = DataLoader(PaderbornWindowDataset(list(samples)), batch_size=BATCH_SIZE, shuffle=False)
    probs = []
    with torch.no_grad():
        for x, _ in loader:
            logits = model(x.to(device))
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def probability_margin(probs: np.ndarray) -> np.ndarray:
    sorted_probs = np.sort(probs, axis=1)
    return sorted_probs[:, -1] - sorted_probs[:, -2]


def entropy(probs: np.ndarray) -> np.ndarray:
    return -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)


def sample_level_rows(
    metadata: Sequence[Dict[str, str]],
    y_true: np.ndarray,
    cnn_pred: np.ndarray,
    resnet_pred: np.ndarray,
    cnn_correct: np.ndarray,
    resnet_correct: np.ndarray,
    cnn_margin: np.ndarray,
    cnn_entropy: np.ndarray,
    cnn_confidence: np.ndarray,
    route_masks: Dict[float, np.ndarray],
) -> List[Dict[str, object]]:
    rows = []
    for index, meta in enumerate(metadata):
        row: Dict[str, object] = {
            "sample_index": index,
            "source_file": meta["source_file"],
            "condition_code": meta["condition_code"],
            "bearing_code": meta["bearing_code"],
            "class_label": meta["class_label"],
            "window_id": meta["window_id"],
            "y_true": int(y_true[index]),
            "y_true_label": CLASS_NAMES[int(y_true[index])],
            "cnn_pred": int(cnn_pred[index]),
            "cnn_pred_label": CLASS_NAMES[int(cnn_pred[index])],
            "resnet_pred": int(resnet_pred[index]),
            "resnet_pred_label": CLASS_NAMES[int(resnet_pred[index])],
            "cnn_correct": bool(cnn_correct[index]),
            "resnet_correct": bool(resnet_correct[index]),
            "recoverable": bool((not cnn_correct[index]) and resnet_correct[index]),
            "cnn_margin": float(cnn_margin[index]),
            "cnn_entropy": float(cnn_entropy[index]),
            "cnn_confidence": float(cnn_confidence[index]),
        }
        for fraction, mask in route_masks.items():
            row[f"routed_by_top{int(fraction * 100)}"] = bool(mask[index])
        rows.append(row)
    return rows


def error_overlap_rows(cnn_correct: np.ndarray, resnet_correct: np.ndarray) -> List[Dict[str, object]]:
    total = len(cnn_correct)
    groups = [
        ("cnn_correct_resnet_correct", cnn_correct & resnet_correct),
        ("cnn_wrong_resnet_correct", (~cnn_correct) & resnet_correct),
        ("cnn_correct_resnet_wrong", cnn_correct & (~resnet_correct)),
        ("cnn_wrong_resnet_wrong", (~cnn_correct) & (~resnet_correct)),
    ]
    return [{"group": name, "count": int(mask.sum()), "proportion": float(mask.mean())} for name, mask in groups]


def routing_hit_rate_rows(
    route_masks: Dict[float, np.ndarray],
    recoverable: np.ndarray,
    harmful: np.ndarray,
) -> List[Dict[str, object]]:
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    total_recoverable = int(recoverable.sum())
    for fraction in ROUTING_FRACTIONS:
        mask = route_masks[fraction]
        routed_count = int(mask.sum())
        dynamic_hits = int((mask & recoverable).sum())
        dynamic_harmful = int((mask & harmful).sum())
        random_hits = []
        random_harmful = []
        for _ in range(RANDOM_REPEATS):
            random_mask = np.zeros(len(recoverable), dtype=bool)
            if routed_count > 0:
                random_mask[rng.choice(len(recoverable), size=routed_count, replace=False)] = True
            random_hits.append(int((random_mask & recoverable).sum()))
            random_harmful.append(int((random_mask & harmful).sum()))
        dynamic_net = dynamic_hits - dynamic_harmful
        random_net = np.asarray(random_hits) - np.asarray(random_harmful)
        rows.append(
            {
                "routing_strategy": f"top{int(fraction * 100)}",
                "target_routing_rate": float(fraction),
                "routed_sample_count": routed_count,
                "actual_routing_rate": float(mask.mean()),
                "dynamic_routed_recoverable_count": dynamic_hits,
                "dynamic_routed_recoverable_rate": float(dynamic_hits / routed_count) if routed_count else math.nan,
                "recoverable_coverage": float(dynamic_hits / total_recoverable) if total_recoverable else math.nan,
                "dynamic_routed_harmful_count": dynamic_harmful,
                "dynamic_routed_harmful_rate": float(dynamic_harmful / routed_count) if routed_count else math.nan,
                "dynamic_net_correction_count": dynamic_net,
                "random_routed_recoverable_count_mean": float(np.mean(random_hits)),
                "random_routed_recoverable_count_std": float(np.std(random_hits)),
                "random_routed_harmful_count_mean": float(np.mean(random_harmful)),
                "random_routed_harmful_count_std": float(np.std(random_harmful)),
                "random_net_correction_count_mean": float(np.mean(random_net)),
                "random_net_correction_count_std": float(np.std(random_net)),
                "dynamic_minus_random_recoverable_count": float(dynamic_hits - np.mean(random_hits)),
                "dynamic_minus_random_harmful_count": float(dynamic_harmful - np.mean(random_harmful)),
                "dynamic_minus_random_net_correction_count": float(dynamic_net - np.mean(random_net)),
            }
        )
    return rows


def class_level_rows(
    y_true: np.ndarray,
    cnn_pred: np.ndarray,
    resnet_pred: np.ndarray,
    cnn_margin: np.ndarray,
    recoverable: np.ndarray,
) -> List[Dict[str, object]]:
    rows = []
    for class_index, class_name in enumerate(CLASS_NAMES):
        mask = y_true == class_index
        if not mask.any():
            continue
        class_recoverable = recoverable[mask]
        rows.append(
            {
                "class_label": class_name,
                "sample_count": int(mask.sum()),
                "cnn_accuracy": float(np.mean(cnn_pred[mask] == y_true[mask])),
                "resnet_accuracy": float(np.mean(resnet_pred[mask] == y_true[mask])),
                "recoverable_sample_count": int(class_recoverable.sum()),
                "recoverable_rate": float(class_recoverable.mean()),
                "average_margin": float(np.mean(cnn_margin[mask])),
                "recoverable_margin_auc": safe_auc(class_recoverable.astype(int), -cnn_margin[mask]),
            }
        )
    return rows


def condition_bearing_rows(
    metadata: Sequence[Dict[str, str]],
    y_true: np.ndarray,
    cnn_pred: np.ndarray,
    resnet_pred: np.ndarray,
    cnn_margin: np.ndarray,
    recoverable: np.ndarray,
    top30_mask: np.ndarray,
) -> List[Dict[str, object]]:
    groups: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for index, meta in enumerate(metadata):
        groups[(meta["condition_code"], meta["bearing_code"])].append(index)

    rows = []
    for (condition_code, bearing_code), indices in sorted(groups.items()):
        idx = np.asarray(indices, dtype=np.int64)
        dynamic_top30_pred = np.where(top30_mask[idx], resnet_pred[idx], cnn_pred[idx])
        rows.append(
            {
                "condition_code": condition_code,
                "bearing_code": bearing_code,
                "sample_count": int(len(idx)),
                "cnn_accuracy": float(np.mean(cnn_pred[idx] == y_true[idx])),
                "resnet_accuracy": float(np.mean(resnet_pred[idx] == y_true[idx])),
                "dynamic_top30_accuracy": float(np.mean(dynamic_top30_pred == y_true[idx])),
                "recoverable_count": int(recoverable[idx].sum()),
                "recoverable_rate": float(np.mean(recoverable[idx])),
                "average_margin": float(np.mean(cnn_margin[idx])),
            }
        )
    return rows


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def make_summary(
    y_true: np.ndarray,
    cnn_pred: np.ndarray,
    resnet_pred: np.ndarray,
    cnn_correct: np.ndarray,
    resnet_correct: np.ndarray,
    recoverable: np.ndarray,
    unrecoverable_wrong: np.ndarray,
    cnn_margin: np.ndarray,
    hit_rows: Sequence[Dict[str, object]],
    class_rows: Sequence[Dict[str, object]],
    condition_rows: Sequence[Dict[str, object]],
) -> Dict[str, object]:
    correct = cnn_correct
    recoverable_count = int(recoverable.sum())
    summary = {
        "sample_count": int(len(y_true)),
        "cnn_accuracy": float(np.mean(cnn_pred == y_true)),
        "resnet_accuracy": float(np.mean(resnet_pred == y_true)),
        "cnn_error_rate": float(np.mean(cnn_pred != y_true)),
        "resnet_error_rate": float(np.mean(resnet_pred != y_true)),
        "recoverable_count": recoverable_count,
        "recoverable_proportion_all_samples": float(np.mean(recoverable)),
        "recoverable_proportion_of_cnn_wrong": float(recoverable_count / np.sum(~cnn_correct)) if np.sum(~cnn_correct) else math.nan,
        "both_wrong_count": int((~cnn_correct & ~resnet_correct).sum()),
        "both_wrong_proportion_all_samples": float(np.mean(~cnn_correct & ~resnet_correct)),
        "margin_auc_for_recoverable": safe_auc(recoverable.astype(int), -cnn_margin),
        "margin_auc_for_cnn_wrong": safe_auc((~cnn_correct).astype(int), -cnn_margin),
        "margin_stats": {
            "recoverable": stats(cnn_margin[recoverable]),
            "unrecoverable_wrong": stats(cnn_margin[unrecoverable_wrong]),
            "cnn_correct": stats(cnn_margin[correct]),
        },
        "cnn_metrics": classification_metrics(y_true, cnn_pred),
        "resnet_metrics": classification_metrics(y_true, resnet_pred),
        "best_dynamic_recoverable_hit_gap": max(row["dynamic_minus_random_recoverable_count"] for row in hit_rows),
        "class_count": len(class_rows),
        "condition_bearing_group_count": len(condition_rows),
    }
    return summary


def stats(values: np.ndarray) -> Dict[str, float]:
    if values.size == 0:
        return {"count": 0, "mean": math.nan, "median": math.nan, "std": math.nan}
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
    }


def plot_recoverable_margin(
    margin: np.ndarray,
    cnn_correct: np.ndarray,
    recoverable: np.ndarray,
    unrecoverable_wrong: np.ndarray,
) -> None:
    labels = ["CNN correct", "Recoverable", "Unrecoverable wrong"]
    values = [margin[cnn_correct], margin[recoverable], margin[unrecoverable_wrong]]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(values, labels=labels, showfliers=False)
    ax.set_ylabel("CNN probability margin")
    ax.set_title("Recoverable vs unrecoverable margin")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "recoverable_vs_unrecoverable_margin.png", dpi=200)
    plt.close(fig)


def plot_margin_by_error_type(
    margin: np.ndarray,
    cnn_correct: np.ndarray,
    recoverable: np.ndarray,
    unrecoverable_wrong: np.ndarray,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0.0, 1.0, 40)
    ax.hist(margin[cnn_correct], bins=bins, alpha=0.5, label="CNN correct")
    ax.hist(margin[recoverable], bins=bins, alpha=0.5, label="Recoverable")
    ax.hist(margin[unrecoverable_wrong], bins=bins, alpha=0.5, label="Unrecoverable wrong")
    ax.set_xlabel("CNN probability margin")
    ax.set_ylabel("Sample count")
    ax.set_title("Margin distribution by error type")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "margin_distribution_by_error_type.png", dpi=200)
    plt.close(fig)


def plot_routing_hit_rate(hit_rows: Sequence[Dict[str, object]]) -> None:
    labels = [str(row["routing_strategy"]) for row in hit_rows]
    dynamic = [float(row["dynamic_routed_recoverable_count"]) for row in hit_rows]
    random = [float(row["random_routed_recoverable_count_mean"]) for row in hit_rows]
    random_std = [float(row["random_routed_recoverable_count_std"]) for row in hit_rows]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - width / 2, dynamic, width, label="Dynamic")
    ax.bar(x + width / 2, random, width, yerr=random_std, capsize=4, label="Random mean")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Routed recoverable samples")
    ax.set_title("Recoverable hit rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "routing_hit_rate.png", dpi=200)
    plt.close(fig)


def write_report(summary: Dict[str, object], hit_rows: Sequence[Dict[str, object]], path: Path) -> None:
    margin_stats = summary["margin_stats"]
    lines = [
        "# Cross-condition Dynamic Routing Failure Analysis",
        "",
        "Scope: offline diagnosis only. No retraining, no architecture changes, no Dynamic Router execution.",
        "",
        "## Error Overlap",
        "",
        f"- Total samples: {summary['sample_count']}",
        f"- CNN accuracy: {summary['cnn_accuracy']:.6f}",
        f"- ResNet1D accuracy: {summary['resnet_accuracy']:.6f}",
        f"- CNN wrong / ResNet correct recoverable samples: {summary['recoverable_count']} ({summary['recoverable_proportion_all_samples']:.6f} of all samples; {summary['recoverable_proportion_of_cnn_wrong']:.6f} of CNN-wrong samples)",
        f"- CNN wrong / ResNet wrong samples: {summary['both_wrong_count']} ({summary['both_wrong_proportion_all_samples']:.6f} of all samples)",
        "",
        "## Margin Separability",
        "",
        f"- Recoverable margin mean/median: {margin_stats['recoverable']['mean']:.6f} / {margin_stats['recoverable']['median']:.6f}",
        f"- Unrecoverable wrong margin mean/median: {margin_stats['unrecoverable_wrong']['mean']:.6f} / {margin_stats['unrecoverable_wrong']['median']:.6f}",
        f"- CNN-correct margin mean/median: {margin_stats['cnn_correct']['mean']:.6f} / {margin_stats['cnn_correct']['median']:.6f}",
        f"- AUC of negative margin for recoverable samples: {summary['margin_auc_for_recoverable']:.6f}",
        f"- AUC of negative margin for CNN-wrong samples: {summary['margin_auc_for_cnn_wrong']:.6f}",
        "",
        "## Routing Hit Rate",
        "",
            "| Strategy | Routed | Dynamic recoverable | Dynamic harmful | Dynamic net | Random net mean/std | Dynamic - random net |",
            "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in hit_rows:
        lines.append(
            "| {routing_strategy} | {routed_sample_count} | {dynamic_routed_recoverable_count} | "
            "{dynamic_routed_harmful_count} | {dynamic_net_correction_count} | "
            "{random_net_correction_count_mean:.2f}/{random_net_correction_count_std:.2f} | "
            "{dynamic_minus_random_net_correction_count:.2f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Answers",
            "",
            "1. ResNet1D has limited but nonzero correction space under cross-condition. The recoverable pool is not large enough to make routing easy, and many CNN errors overlap with ResNet errors.",
            f"2. CNN wrong / ResNet correct proportion is {summary['recoverable_proportion_all_samples']:.6f} of all test samples and {summary['recoverable_proportion_of_cnn_wrong']:.6f} of CNN-wrong samples.",
            "3. Margin captures recoverable samples better than random, but it also routes many harmful samples where CNN is correct and ResNet is wrong; this weakens the net correction benefit.",
            "4. Dynamic routing is close to random because the recoverable-hit advantage is partly cancelled by harmful routing and by the large pool of samples where both models are wrong. The signal finds difficult samples, but cross-domain difficulty is not the same as ResNet-recoverability.",
            "5. Failure type: D. It is a joint effect of routing-signal weakness for recoverable samples, limited expert generalization, and domain shift causing high error overlap.",
            "6. Recommendation: use Dynamic primarily as in-condition efficient inference for now; for cross-condition, introduce domain adaptation or other cross-domain robustness work before making a dynamic-routing claim. Do not claim cross-condition dynamic effectiveness from the current pilot.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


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
