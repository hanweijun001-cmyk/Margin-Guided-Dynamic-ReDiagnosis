"""Search fixed strong-expert candidates without running Dynamic Router."""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.preprocess_cwru import preprocess_cwru
from evaluate.baseline_compare import plot_accuracy_latency, train_and_evaluate_baseline
from models.resnet1d import ResNet1D
from models.se_cnn import SECNN1D
from models.tcn import TCN1D


def run_strong_expert_search(
    config_path: str | Path = "configs/phase1.yaml",
    baseline_dir: str | Path = "results/baseline_compare",
    output_dir: str | Path = "results/strong_expert_search",
) -> Dict[str, object]:
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from data.dataset import CWRUBearingDataset

    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    output_dir = Path(output_dir)
    baseline_dir = Path(baseline_dir)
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
    batch_size = 64
    learning_rate = 0.001
    epochs = 50
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(CWRUBearingDataset(processed_file, splits_dir / "train.csv"), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(CWRUBearingDataset(processed_file, splits_dir / "validation.csv"), batch_size=batch_size)
    test_loader = DataLoader(CWRUBearingDataset(processed_file, splits_dir / "test.csv"), batch_size=batch_size)

    results = []
    for model_name in ("cnn", "transformer1d"):
        results.append(copy_existing_baseline(model_name, baseline_dir, output_dir))

    candidates = [
        ("resnet1d", ResNet1D(num_classes=num_classes).to(device)),
        ("tcn", TCN1D(num_classes=num_classes).to(device)),
        ("se_cnn", SECNN1D(num_classes=num_classes).to(device)),
    ]
    for name, model in candidates:
        model_dir = output_dir / name
        model_dir.mkdir(parents=True, exist_ok=True)
        result = train_and_evaluate_baseline(
            name=name,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            epochs=epochs,
            learning_rate=learning_rate,
            input_length=input_length,
            class_names=class_names,
            output_dir=model_dir,
        )
        results.append(result)
        (output_dir / f"{name}_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    write_metrics_csv(results, output_dir / "metrics.csv")
    write_strong_comparison(results, output_dir / "comparison.md")
    plot_accuracy_latency(results, output_dir / "accuracy_latency_plot.png")
    (output_dir / "protocol.json").write_text(
        json.dumps(
            {
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "device": str(device),
                "split_strategy": "fault raw-file split; Normal_0 window split",
                "dynamic_router": "not run",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"output_dir": str(output_dir), "results": results}


def copy_existing_baseline(model_name: str, baseline_dir: Path, output_dir: Path) -> Dict[str, object]:
    metrics_name = "cnn_metrics.json" if model_name == "cnn" else "transformer_metrics.json"
    source_metrics = baseline_dir / metrics_name
    if not source_metrics.exists():
        raise FileNotFoundError(f"Missing baseline metrics: {source_metrics}. Run baseline_compare first.")
    result = json.loads(source_metrics.read_text(encoding="utf-8"))
    target_metrics = output_dir / metrics_name
    target_metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")
    source_dir = baseline_dir / model_name
    target_dir = output_dir / model_name
    if source_dir.exists():
        shutil.copytree(source_dir, target_dir)
    return result


def write_metrics_csv(rows: Iterable[Dict[str, object]], output_path: Path) -> Path:
    fields = [
        "model",
        "best_validation_accuracy",
        "test_accuracy",
        "precision",
        "recall",
        "f1",
        "latency_ms",
        "params",
        "flops",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            test = row["test"]
            writer.writerow(
                {
                    "model": row["model"],
                    "best_validation_accuracy": row["best_validation_accuracy"],
                    "test_accuracy": test["accuracy"],
                    "precision": test["precision"],
                    "recall": test["recall"],
                    "f1": test["f1"],
                    "latency_ms": row["latency_ms"],
                    "params": row["params"],
                    "flops": row["flops"],
                }
            )
    return output_path


def write_strong_comparison(rows: Iterable[Dict[str, object]], output_path: Path) -> Path:
    rows = list(rows)
    cnn = next(row for row in rows if row["model"] == "cnn")
    candidates = [row for row in rows if row["model"] not in ("cnn", "transformer1d")]
    eligible = [row for row in candidates if is_strong_expert(row, cnn)]
    best = max(eligible, key=lambda row: (float(row["test"]["f1"]), float(row["test"]["accuracy"])), default=None)

    lines = [
        "# Strong Expert Search",
        "",
        "Dynamic Router was not run.",
        "",
        "## Metrics",
        "",
        "| Model | Best Val Acc | Test Acc | Precision | Recall | F1 | Latency ms | Params | FLOPs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        test = row["test"]
        lines.append(
            f"| {row['model']} | {row['best_validation_accuracy']} | {test['accuracy']} | {test['precision']} | {test['recall']} | {test['f1']} | {row['latency_ms']} | {row['params']} | {row['flops']} |"
        )
    lines.extend(["", "## Strong Expert Judgement", ""])
    if best:
        lines.append(f"- Recommended strong expert: `{best['model']}`")
        lines.append("- Reason: test accuracy or F1 is higher than CNN while latency/params are also higher, forming an accuracy-efficiency tradeoff.")
    else:
        lines.append("- Recommended strong expert: none")
        lines.append("- Reason: no candidate clearly improves test accuracy or F1 over CNN while forming the intended accuracy-efficiency tradeoff.")
    lines.extend(["", "## Candidate Checks", ""])
    for row in candidates:
        lines.append(f"- `{row['model']}`: strong_expert={is_strong_expert(row, cnn)}")
    lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def is_strong_expert(candidate: Dict[str, object], cnn: Dict[str, object]) -> bool:
    test = candidate["test"]
    cnn_test = cnn["test"]
    better_quality = float(test["accuracy"]) > float(cnn_test["accuracy"]) + 0.02 or float(test["f1"]) > float(cnn_test["f1"]) + 0.02
    higher_cost = float(candidate["latency_ms"]) > float(cnn["latency_ms"]) and int(candidate["params"]) > int(cnn["params"])
    return bool(better_quality and higher_cost)


def _reset_output_dir(output_dir: Path) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    print(json.dumps(run_strong_expert_search(), indent=2))
