"""Noise Robustness Pilot for uncertainty-driven CNN re-diagnosis."""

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

from evaluate.adaptive_rediagnosis import adaptive_predictions, entropy_thresholds, neighbor_indices
from evaluate.metrics import classification_metrics, estimate_flops
from models.cnn import CNN1D
from models.difficulty import prediction_entropy


SNR_LEVELS = [None, 8.0, 4.0, 0.0, -4.0]


def add_gaussian_noise_snr(samples: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32)
    noisy = np.empty_like(samples)
    for idx, sample in enumerate(samples):
        signal_power = float(np.mean(sample**2))
        noise_power = signal_power / (10.0 ** (snr_db / 10.0))
        noise = rng.normal(0.0, np.sqrt(noise_power), size=sample.shape).astype(np.float32)
        noisy[idx] = sample + noise
    return noisy


def estimate_snr_db(signal: np.ndarray, noise: np.ndarray) -> float:
    return float(10.0 * np.log10(np.mean(np.asarray(signal) ** 2) / max(np.mean(np.asarray(noise) ** 2), 1e-12)))


def noisy_samples_for_snr(samples: np.ndarray, snr_db: float | None, seed: int) -> np.ndarray:
    if snr_db is None:
        return np.asarray(samples, dtype=np.float32).copy()
    return add_gaussian_noise_snr(samples, snr_db, np.random.default_rng(seed))


def random_mask_like(mask: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected = np.zeros(mask.shape[0], dtype=bool)
    n = int(mask.sum())
    if n:
        selected[rng.choice(mask.shape[0], size=n, replace=False)] = True
    return selected


def run_noise_robustness(output_dir: str | Path = "results/noise_robustness") -> Dict[str, object]:
    import torch

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load("data/processed/cwru_windows.npz") as data:
        samples = data["samples"].astype(np.float32)
        labels = data["labels"].astype(np.int64)
        source_files = data["source_files"].astype(str)
        class_names = [str(item) for item in data["class_names"].tolist()]

    split_indices = {split: read_split_indices(Path("data/splits") / f"{split}.csv") for split in ("validation", "test")}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN1D(num_classes=len(class_names)).to(device)
    checkpoint = torch.load("results/baseline_compare/cnn/best_checkpoint.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    flops_per_window = estimate_flops(model, (1, 1, samples.shape[-1]))

    rows = []
    thresholds_by_snr = {}
    entropy_summary = {}
    for snr in SNR_LEVELS:
        tag = snr_tag(snr)
        seed = 1000 if snr is None else int(1000 + (snr + 20) * 10)
        noisy = noisy_samples_for_snr(samples, snr, seed=seed)
        val_probs, _ = predict_indices(model, noisy, split_indices["validation"], device)
        val_entropies = np.asarray([prediction_entropy(row) for row in val_probs])
        thresholds = entropy_thresholds(val_entropies)
        thresholds_by_snr[tag] = thresholds
        test_indices = split_indices["test"]
        y_true = labels[test_indices]
        center_probs, center_latency = predict_indices(model, noisy, test_indices, device)
        voted_probs, voting_latency = voting_probabilities(model, noisy, test_indices, source_files, device)
        entropies = np.asarray([prediction_entropy(row) for row in center_probs])
        entropy_summary[tag] = {"validation_mean": float(val_entropies.mean()), "test_mean": float(entropies.mean())}

        rows.append(strategy_row(tag, "cnn_single_window", y_true, np.argmax(center_probs, axis=1), center_latency, 0.0, 0.0, flops_per_window))
        rows.append(strategy_row(tag, "cnn_all_voting", y_true, np.argmax(voted_probs, axis=1), voting_latency, 2.0, 1.0, flops_per_window))
        for threshold_name, threshold in thresholds.items():
            adaptive_pred, mask = adaptive_predictions(center_probs, voted_probs, entropies, threshold)
            voting_rate = float(mask.mean())
            rows.append(
                strategy_row(
                    tag,
                    f"adaptive_{threshold_name}",
                    y_true,
                    adaptive_pred,
                    center_latency + voting_rate * max(voting_latency - center_latency, 0.0),
                    2.0 * voting_rate,
                    voting_rate,
                    flops_per_window,
                )
            )
            random_rows = []
            for random_seed in (0, 1, 2):
                random_mask = random_mask_like(mask, random_seed)
                random_pred = np.where(random_mask, np.argmax(voted_probs, axis=1), np.argmax(center_probs, axis=1))
                random_rows.append(
                    strategy_row(
                        tag,
                        f"random_{threshold_name}_seed{random_seed}",
                        y_true,
                        random_pred,
                        center_latency + float(random_mask.mean()) * max(voting_latency - center_latency, 0.0),
                        2.0 * float(random_mask.mean()),
                        float(random_mask.mean()),
                        flops_per_window,
                    )
                )
            rows.extend(random_rows)
            rows.append(mean_std_random_row(tag, threshold_name, random_rows))

    write_outputs(rows, thresholds_by_snr, entropy_summary, output_dir)
    return {"output_dir": str(output_dir), "rows": rows, "thresholds": thresholds_by_snr}


def read_split_indices(path: Path) -> np.ndarray:
    return np.asarray([int(row["index"]) for row in csv.DictReader(path.open(newline="", encoding="utf-8"))], dtype=np.int64)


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
    return np.concatenate(probs), float(elapsed * 1000.0 / max(count, 1))


def voting_probabilities(model, samples: np.ndarray, indices: np.ndarray, source_files: np.ndarray, device) -> Tuple[np.ndarray, float]:
    voted = []
    elapsed = 0.0
    for index in indices:
        neighbors = np.asarray(neighbor_indices(int(index), source_files), dtype=np.int64)
        probs, latency = predict_indices(model, samples, neighbors, device, batch_size=3)
        elapsed += latency * 3.0
        voted.append(probs.mean(axis=0))
    return np.asarray(voted, dtype=np.float32), float(elapsed / max(len(indices), 1))


def strategy_row(snr_tag_value, strategy, y_true, y_pred, latency_ms, extra_windows_per_sample, voting_rate, flops_per_window):
    metrics = classification_metrics(y_true, y_pred)
    return {
        "snr": snr_tag_value,
        "strategy": strategy,
        **metrics,
        "latency_ms": float(latency_ms),
        "flops": None if flops_per_window is None else int(flops_per_window * (1.0 + extra_windows_per_sample)),
        "voting_rate": float(voting_rate),
        "extra_windows_per_sample": float(extra_windows_per_sample),
    }


def mean_std_random_row(snr, threshold_name, random_rows):
    row = {"snr": snr, "strategy": f"random_{threshold_name}_mean_std"}
    for field in ("accuracy", "precision", "recall", "f1", "latency_ms", "flops", "voting_rate", "extra_windows_per_sample"):
        values = np.asarray([float(item[field]) for item in random_rows])
        row[f"{field}_mean"] = float(values.mean())
        row[f"{field}_std"] = float(values.std(ddof=0))
    return row


def snr_tag(snr: float | None) -> str:
    return "clean" if snr is None else f"{int(snr)}dB"


def snr_order(tag: str) -> int:
    order = {"clean": 100, "8dB": 8, "4dB": 4, "0dB": 0, "-4dB": -4}
    return order[tag]


def write_outputs(rows, thresholds_by_snr, entropy_summary, output_dir: Path):
    (output_dir / "metrics.json").write_text(json.dumps({"thresholds": thresholds_by_snr, "entropy": entropy_summary, "rows": rows}, indent=2), encoding="utf-8")
    write_metrics_csv(rows, output_dir / "metrics.csv")
    plot_metric_vs_snr(rows, "accuracy", output_dir / "accuracy_vs_snr.png")
    plot_metric_vs_snr(rows, "f1", output_dir / "f1_vs_snr.png")
    plot_metric_vs_snr(rows, "flops", output_dir / "flops_vs_snr.png")
    plot_entropy_vs_snr(entropy_summary, output_dir / "entropy_vs_snr.png")
    plot_adaptive_vs_random(rows, output_dir / "adaptive_vs_random.png")
    (output_dir / "comparison.md").write_text(comparison_md(rows), encoding="utf-8")


def write_metrics_csv(rows, path: Path):
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_metric_vs_snr(rows, metric, path: Path):
    strategies = ["cnn_single_window", "cnn_all_voting", "adaptive_top25", "adaptive_top50", "adaptive_top75"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for strategy in strategies:
        selected = [row for row in rows if row.get("strategy") == strategy and metric in row]
        selected.sort(key=lambda row: snr_order(row["snr"]), reverse=True)
        ax.plot([row["snr"] for row in selected], [float(row[metric]) for row in selected], marker="o", label=strategy)
    ax.set_xlabel("SNR")
    ax.set_ylabel(metric)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_entropy_vs_snr(entropy_summary, path: Path):
    items = sorted(entropy_summary.items(), key=lambda item: snr_order(item[0]), reverse=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([key for key, _ in items], [value["test_mean"] for _, value in items], marker="o", label="test")
    ax.plot([key for key, _ in items], [value["validation_mean"] for _, value in items], marker="o", label="validation")
    ax.set_xlabel("SNR")
    ax.set_ylabel("Mean prediction entropy")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_adaptive_vs_random(rows, path: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for threshold in ("top25", "top50", "top75"):
        adaptive = [row for row in rows if row.get("strategy") == f"adaptive_{threshold}"]
        random = [row for row in rows if row.get("strategy") == f"random_{threshold}_mean_std"]
        adaptive.sort(key=lambda row: snr_order(row["snr"]), reverse=True)
        random.sort(key=lambda row: snr_order(row["snr"]), reverse=True)
        ax.plot([row["snr"] for row in adaptive], [float(row["f1"]) for row in adaptive], marker="o", label=f"adaptive_{threshold}")
        ax.plot([row["snr"] for row in random], [float(row["f1_mean"]) for row in random], linestyle="--", marker="x", label=f"random_{threshold}")
    ax.set_xlabel("SNR")
    ax.set_ylabel("F1")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def comparison_md(rows) -> str:
    lines = [
        "# Noise Robustness Pilot",
        "",
        "Dynamic Router was not run. No additional models were trained.",
        "",
        "## Summary",
        "",
        "| SNR | Strategy | Accuracy | F1 | FLOPs | Voting rate | Extra windows/sample |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if "accuracy" not in row:
            continue
        lines.append(f"| {row['snr']} | {row['strategy']} | {row['accuracy']} | {row['f1']} | {row['flops']} | {row['voting_rate']} | {row['extra_windows_per_sample']} |")
    lines.extend(["", "## Random Mean/Std", ""])
    for row in rows:
        if str(row["strategy"]).endswith("mean_std"):
            lines.append(f"- {row['snr']} {row['strategy']}: accuracy {row['accuracy_mean']} +/- {row['accuracy_std']}, F1 {row['f1_mean']} +/- {row['f1_std']}")
    lines.extend(["", "## Judgement", ""])
    by_key = {(row["snr"], row["strategy"]): row for row in rows}
    any_noisy_adaptive_clearly_beats_random = False
    for snr in [snr_tag(item) for item in SNR_LEVELS]:
        single = by_key[(snr, "cnn_single_window")]
        all_vote = by_key[(snr, "cnn_all_voting")]
        lines.append(f"### {snr}")
        lines.append(f"- single accuracy/F1: {single['accuracy']} / {single['f1']}")
        lines.append(f"- all-voting accuracy/F1: {all_vote['accuracy']} / {all_vote['f1']}")
        for threshold in ("top25", "top50", "top75"):
            adaptive = by_key[(snr, f"adaptive_{threshold}")]
            random = by_key[(snr, f"random_{threshold}_mean_std")]
            beats_random_mean = float(adaptive["accuracy"]) > float(random["accuracy_mean"]) or float(adaptive["f1"]) > float(random["f1_mean"])
            beats_random_mean_plus_std = (
                float(adaptive["accuracy"]) > float(random["accuracy_mean"]) + float(random["accuracy_std"])
                or float(adaptive["f1"]) > float(random["f1_mean"]) + float(random["f1_std"])
            )
            if snr != "clean":
                any_noisy_adaptive_clearly_beats_random = any_noisy_adaptive_clearly_beats_random or beats_random_mean_plus_std
            lines.append(f"- adaptive_{threshold} beats random mean: {beats_random_mean}")
            lines.append(f"- adaptive_{threshold} beats random mean+std: {beats_random_mean_plus_std}")
        lines.append("")
    if not any_noisy_adaptive_clearly_beats_random:
        lines.append("Stop condition: Adaptive voting did not clearly outperform random voting under any noisy SNR/threshold by the mean+std criterion. Stop CWRU adaptive route and consider Paderborn dataset.")
    else:
        lines.append("Adaptive voting beats random mean+std in at least one noisy SNR/threshold setting, but inspect effect size before expanding.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(json.dumps(run_noise_robustness(), indent=2))
