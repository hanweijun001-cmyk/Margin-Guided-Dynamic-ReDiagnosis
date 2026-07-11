"""Generate a non-training environment report."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path


def collect_environment() -> dict:
    report = {
        "python_version": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "torch_installed": False,
        "torch_version": None,
        "cuda_available": None,
        "cuda_version": None,
        "cudnn_version": None,
        "gpu_count": None,
        "gpus": [],
        "nvidia_smi": _collect_nvidia_smi(),
    }
    try:
        import torch
    except ModuleNotFoundError as exc:
        report["torch_error"] = repr(exc)
        return report

    report["torch_installed"] = True
    report["torch_version"] = torch.__version__
    report["cuda_available"] = bool(torch.cuda.is_available())
    report["cuda_version"] = torch.version.cuda
    report["cudnn_version"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    report["gpu_count"] = torch.cuda.device_count()
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        report["gpus"].append(
            {
                "index": index,
                "name": props.name,
                "total_memory_gb": round(props.total_memory / (1024**3), 2),
                "capability": f"{props.major}.{props.minor}",
            }
        )
    return report


def _collect_nvidia_smi() -> dict:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        return {"available": False, "error": str(exc), "gpus": []}
    gpus = []
    for index, line in enumerate(completed.stdout.strip().splitlines()):
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 3:
            gpus.append({"index": index, "name": parts[0], "driver_version": parts[1], "memory_total": parts[2]})
    return {"available": bool(gpus), "gpus": gpus}


def write_environment_report(output_dir: str | Path = "results") -> dict:
    report = collect_environment()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "environment_report.json"
    md_path = output_dir / "environment_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_to_markdown(report), encoding="utf-8")
    return {"report": report, "json": str(json_path), "markdown": str(md_path)}


def _to_markdown(report: dict) -> str:
    lines = [
        "# Environment Report",
        "",
        f"- Python: {report['python_version']}",
        f"- Platform: {report['platform']}",
        f"- PyTorch installed: {report['torch_installed']}",
        f"- PyTorch version: {report['torch_version']}",
        f"- CUDA available: {report['cuda_available']}",
        f"- CUDA version: {report['cuda_version']}",
        f"- cuDNN version: {report['cudnn_version']}",
        f"- GPU count: {report['gpu_count']}",
    ]
    if report.get("torch_error"):
        lines.append(f"- Torch error: `{report['torch_error']}`")
    if report["gpus"]:
        lines.append("")
        lines.append("## GPUs")
        for gpu in report["gpus"]:
            lines.append(
                f"- GPU {gpu['index']}: {gpu['name']}, {gpu['total_memory_gb']} GB, capability {gpu['capability']}"
            )
    nvidia_smi = report.get("nvidia_smi", {})
    lines.append("")
    lines.append("## NVIDIA-SMI")
    lines.append(f"- Available: {nvidia_smi.get('available')}")
    for gpu in nvidia_smi.get("gpus", []):
        lines.append(
            f"- GPU {gpu['index']}: {gpu['name']}, driver {gpu['driver_version']}, memory {gpu['memory_total']}"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    result = write_environment_report()
    print(json.dumps(result, indent=2))
