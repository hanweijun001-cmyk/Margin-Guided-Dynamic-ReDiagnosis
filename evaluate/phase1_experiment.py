"""Phase-1 two-expert training and dynamic inference experiment."""

from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path
import sys
from typing import Dict, Iterable, Tuple

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import CWRUBearingDataset
from data.preprocess_cwru import preprocess_cwru
from evaluate.metrics import classification_metrics, count_parameters, estimate_flops, plot_pareto_curve, save_metrics_csv
from models.difficulty import prediction_entropy
from models.router import TwoExpertRouter
from train.phase1_train import train_model


def dynamic_predictions_from_probabilities(
    cnn_probs: np.ndarray,
    transformer_probs: np.ndarray,
    threshold: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    difficulties = np.asarray([prediction_entropy(row) for row in cnn_probs], dtype=np.float32)
    route_mask = difficulties >= threshold
    cnn_pred = np.argmax(cnn_probs, axis=1)
    transformer_pred = np.argmax(transformer_probs, axis=1)
    final_pred = np.where(route_mask, transformer_pred, cnn_pred)
    return final_pred.astype(np.int64), route_mask.astype(bool), difficulties


def run_phase1(config_path: str | Path = "configs/phase1.yaml") -> Dict[str, object]:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    from models.cnn import CNN1D
    from models.transformer1d import Transformer1D

    config_path = Path(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    phase_dir = Path(config["outputs"]["phase_dir"])
    if phase_dir.exists():
        for child in phase_dir.iterdir():
            if child.name == "README.md":
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    phase_dir.mkdir(parents=True, exist_ok=True)
    log_path = phase_dir / "experiment_log.md"
    log_lines = ["# Phase 1 Experiment Log", ""]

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
    log_lines.append("- Preprocessed CWRU raw `.mat` files into windows using current split strategy.")

    with np.load(processed_file) as data:
        num_classes = int(len(np.unique(data["labels"])))
        input_length = int(data["samples"].shape[-1])
    train_ds = CWRUBearingDataset(processed_file, Path(dataset_cfg["splits_dir"]) / "train.csv")
    val_ds = CWRUBearingDataset(processed_file, Path(dataset_cfg["splits_dir"]) / "validation.csv")
    test_ds = CWRUBearingDataset(processed_file, Path(dataset_cfg["splits_dir"]) / "test.csv")
    batch_size = int(config["training"]["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    requested_device = config["training"].get("device", "auto")
    device = torch.device("cuda" if requested_device == "auto" and torch.cuda.is_available() else "cpu")
    log_lines.append(f"- Device: `{device}`")
    log_lines.append(f"- Classes: {num_classes}; input length: {input_length}")

    models = {
        "cnn": CNN1D(num_classes=num_classes).to(device),
        "transformer1d": Transformer1D(num_classes=num_classes).to(device),
    }
    rows = []
    prob_cache = {}
    labels = None
    for name, model in models.items():
        checkpoint = phase_dir / f"{name}_checkpoint.pt"
        train_log = phase_dir / f"{name}_training_log.csv"
        train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=int(config["training"]["epochs"]),
            learning_rate=float(config["training"]["learning_rate"]),
            log_path=train_log,
        )
        torch.save({"model_state_dict": model.state_dict(), "num_classes": num_classes, "input_length": input_length}, checkpoint)
        y_true, probs, latency_ms = _predict_probabilities(model, test_loader, device)
        labels = y_true
        prob_cache[name] = probs
        preds = np.argmax(probs, axis=1)
        row = _result_row(name, y_true, preds, model, latency_ms, input_length, batch_size=1)
        rows.append(row)
        log_lines.append(f"- Trained and evaluated `{name}`. Checkpoint: `{checkpoint}`")

    router = TwoExpertRouter(threshold=float(config["router"]["threshold"]))
    dynamic_pred, route_mask, difficulties = dynamic_predictions_from_probabilities(
        prob_cache["cnn"], prob_cache["transformer1d"], router.threshold
    )
    cnn_latency = float(rows[0]["latency_ms"])
    transformer_latency = float(rows[1]["latency_ms"])
    route_rate = float(route_mask.mean()) if route_mask.size else 0.0
    dynamic_latency = cnn_latency + route_rate * transformer_latency
    dynamic_row = _result_row("dynamic", labels, dynamic_pred, None, dynamic_latency, input_length, batch_size=1)
    dynamic_row["params"] = int(rows[0]["params"] + rows[1]["params"])
    dynamic_row["flops"] = _combine_flops(rows[0]["flops"], rows[1]["flops"], route_rate)
    dynamic_row["route_to_transformer_rate"] = route_rate
    rows.append(dynamic_row)

    metrics_path = save_metrics_csv(rows, phase_dir / "metrics.csv")
    plot_path = plot_pareto_curve(rows, phase_dir / "pareto_curve.png")
    metrics_json = phase_dir / "metrics.json"
    metrics_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (phase_dir / "config.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
    _write_difficulty_csv(phase_dir / "difficulty_scores.csv", difficulties, route_mask)
    comparison_path = phase_dir / "comparison.md"
    comparison_path.write_text(_comparison_md(rows), encoding="utf-8")

    if not _dynamic_has_advantage(rows):
        log_lines.append("")
        log_lines.append("## Stop Condition")
        log_lines.append("Dynamic inference is not on the accuracy-efficiency Pareto frontier against fixed baselines.")
    else:
        log_lines.append("")
        log_lines.append("## Observation")
        log_lines.append("Dynamic inference showed an accuracy-efficiency advantage under the configured threshold.")
    log_lines.append(f"- Metrics: `{metrics_path}`")
    log_lines.append(f"- Pareto curve: `{plot_path}`")
    log_lines.append(f"- Comparison: `{comparison_path}`")
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return {"phase_dir": str(phase_dir), "metrics": rows, "log": str(log_path)}


def _predict_probabilities(model, loader, device) -> Tuple[np.ndarray, np.ndarray, float]:
    import torch

    model.eval()
    labels = []
    probs = []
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
            labels.append(y.numpy())
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    latency_ms = elapsed * 1000.0 / max(samples, 1)
    return np.concatenate(labels), np.concatenate(probs), float(latency_ms)


def _result_row(name, y_true, y_pred, model, latency_ms: float, input_length: int, batch_size: int) -> Dict[str, object]:
    metrics = classification_metrics(y_true, y_pred)
    row = {"model": name, **metrics, "latency_ms": latency_ms}
    if model is None:
        row["params"] = 0
        row["flops"] = None
    else:
        row["params"] = count_parameters(model)
        row["flops"] = estimate_flops(model, (batch_size, 1, input_length))
    return row


def _combine_flops(cnn_flops, transformer_flops, route_rate: float):
    if cnn_flops in (None, "") or transformer_flops in (None, ""):
        return None
    return int(float(cnn_flops) + route_rate * float(transformer_flops))


def _write_difficulty_csv(path: Path, difficulties: np.ndarray, route_mask: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["index", "prediction_entropy", "route_to_transformer"])
        writer.writeheader()
        for index, (difficulty, routed) in enumerate(zip(difficulties, route_mask)):
            writer.writerow({"index": index, "prediction_entropy": float(difficulty), "route_to_transformer": bool(routed)})


def _dynamic_has_advantage(rows: Iterable[Dict[str, object]]) -> bool:
    by_name = {row["model"]: row for row in rows}
    dynamic = by_name["dynamic"]
    baselines = [by_name["cnn"], by_name["transformer1d"]]
    return not any(_dominates(baseline, dynamic) for baseline in baselines)


def _dominates(candidate: Dict[str, object], target: Dict[str, object]) -> bool:
    return (
        float(candidate["accuracy"]) >= float(target["accuracy"])
        and float(candidate["latency_ms"]) <= float(target["latency_ms"])
        and float(candidate["flops"]) <= float(target["flops"])
        and (
            float(candidate["accuracy"]) > float(target["accuracy"])
            or float(candidate["latency_ms"]) < float(target["latency_ms"])
            or float(candidate["flops"]) < float(target["flops"])
        )
    )


def _comparison_md(rows: Iterable[Dict[str, object]]) -> str:
    rows = list(rows)
    by_name = {row["model"]: row for row in rows}
    dynamic = by_name["dynamic"]
    cnn = by_name["cnn"]
    transformer = by_name["transformer1d"]
    advantage = _dynamic_has_advantage(rows)
    dominated_by = [
        row["model"]
        for row in (cnn, transformer)
        if _dominates(row, dynamic)
    ]
    lines = [
        "# Phase 1 Comparison",
        "",
        "Difficulty estimator: prediction entropy only.",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | Latency ms | Params | FLOPs | Route to Transformer |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {model} | {accuracy:.6f} | {precision:.6f} | {recall:.6f} | {f1:.6f} | {latency_ms:.6f} | {params} | {flops} | {route} |".format(
                model=row["model"],
                accuracy=float(row["accuracy"]),
                precision=float(row["precision"]),
                recall=float(row["recall"]),
                f1=float(row["f1"]),
                latency_ms=float(row["latency_ms"]),
                params=row.get("params", ""),
                flops=row.get("flops", ""),
                route=row.get("route_to_transformer_rate", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Pareto Observation",
            "",
            f"- Dynamic accuracy >= CNN accuracy: {float(dynamic['accuracy']) >= float(cnn['accuracy'])}",
            f"- Dynamic accuracy >= Transformer accuracy: {float(dynamic['accuracy']) >= float(transformer['accuracy'])}",
            f"- Dynamic latency < Transformer latency: {float(dynamic['latency_ms']) < float(transformer['latency_ms'])}",
            f"- Dynamic dominated by fixed baselines: {dominated_by}",
            f"- Dynamic is on the fixed-model Pareto frontier by current rule: {advantage}",
            "",
            "This is a sanity experiment, not a tuned final result.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        result = run_phase1()
    except Exception as exc:
        phase_dir = Path("results/phase1")
        phase_dir.mkdir(parents=True, exist_ok=True)
        (phase_dir / "experiment_log.md").write_text(
            "# Phase 1 Experiment Log\n\n"
            "Experiment did not run to completion.\n\n"
            f"Reason: `{type(exc).__name__}: {exc}`\n",
            encoding="utf-8",
        )
        raise
    print(json.dumps(result, indent=2))
