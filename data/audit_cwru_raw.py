"""Audit official CWRU raw `.mat` files and create file-level splits."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.io import loadmat


EXPECTED_LAYOUT = {
    "Normal": ["Normal_0.mat"],
    "InnerRace": ["IR007.mat", "IR014.mat", "IR021.mat"],
    "Ball": ["B007.mat", "B014.mat", "B021.mat"],
    "OuterRace": ["OR007.mat", "OR014.mat", "OR021.mat"],
}

FILE_LEVEL_SPLITS = {
    "train": [
        "Normal/Normal_0.mat",
        "InnerRace/IR007.mat",
        "Ball/B007.mat",
        "OuterRace/OR007.mat",
    ],
    "validation": [
        "InnerRace/IR014.mat",
        "Ball/B014.mat",
        "OuterRace/OR014.mat",
    ],
    "test": [
        "InnerRace/IR021.mat",
        "Ball/B021.mat",
        "OuterRace/OR021.mat",
    ],
}


def audit_cwru_raw(raw_dir: str | Path = "data/raw", splits_dir: str | Path = "data/splits", results_dir: str | Path = "results") -> Dict[str, object]:
    raw_dir = Path(raw_dir)
    splits_dir = Path(splits_dir)
    results_dir = Path(results_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    records = []
    missing = []
    for category, filenames in EXPECTED_LAYOUT.items():
        for filename in filenames:
            path = raw_dir / category / filename
            if not path.exists():
                missing.append(str(path))
                continue
            records.append(_audit_file(path, raw_dir))

    split_records = _write_file_splits(raw_dir, splits_dir)
    window_split_records = _audit_window_splits(splits_dir)
    report = {
        "raw_dir": str(raw_dir),
        "expected_layout": EXPECTED_LAYOUT,
        "missing_files": missing,
        "files": records,
        "splits": split_records,
        "window_splits": window_split_records,
        "leakage_policy": "Splits are defined at raw-file level before windowing; windows from one raw signal must not cross train/validation/test.",
        "primary_channel": "DE (Drive End)",
        "status": "complete" if not missing and len(records) == 10 else "incomplete",
        "limitations": [
            "Only Normal_0 is included by request, so Normal appears only in the train split under the leakage-safe file split.",
            "OuterRace files use the 12k drive-end centered @6:00 fault position.",
        ],
    }
    (results_dir / "data_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (results_dir / "data_audit.md").write_text(_audit_report_md(report), encoding="utf-8")
    if missing:
        raise FileNotFoundError("Missing expected CWRU files: " + ", ".join(missing))
    return report


def _audit_file(path: Path, raw_dir: Path) -> Dict[str, object]:
    mat = loadmat(path)
    variables = []
    channels = {"DE": False, "FE": False, "BA": False, "RPM": False}
    signal_lengths = {}
    for key, value in mat.items():
        if key.startswith("__"):
            continue
        arr = np.asarray(value).squeeze()
        shape = list(np.asarray(value).shape)
        length = int(arr.size) if np.issubdtype(arr.dtype, np.number) else None
        variables.append({"name": key, "shape": shape, "length": length, "dtype": str(arr.dtype)})
        upper = key.upper()
        for channel in channels:
            if channel in upper:
                channels[channel] = True
        if key.upper().endswith("_DE_TIME") or "_DE_TIME" in key.upper():
            signal_lengths["DE"] = int(arr.size)
        if key.upper().endswith("_FE_TIME") or "_FE_TIME" in key.upper():
            signal_lengths["FE"] = int(arr.size)
        if key.upper().endswith("_BA_TIME") or "_BA_TIME" in key.upper():
            signal_lengths["BA"] = int(arr.size)

    rel = path.relative_to(raw_dir).as_posix()
    sampling_frequency_hz = 48000 if rel == "Normal/Normal_0.mat" else 12000
    return {
        "relative_path": rel,
        "file_name": path.name,
        "category": path.parent.name,
        "size_bytes": path.stat().st_size,
        "variables": variables,
        "signal_lengths": signal_lengths,
        "sampling_frequency_hz": sampling_frequency_hz,
        "channels_present": channels,
        "readable": True,
    }


def _write_file_splits(raw_dir: Path, splits_dir: Path) -> Dict[str, List[str]]:
    written = {}
    for split, rel_paths in FILE_LEVEL_SPLITS.items():
        path = splits_dir / f"{split}_files.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["relative_path", "category", "file_name"])
            writer.writeheader()
            for rel in rel_paths:
                writer.writerow(
                    {
                        "relative_path": rel,
                        "category": Path(rel).parts[0],
                        "file_name": Path(rel).name,
                    }
                )
        written[split] = rel_paths
    readme = splits_dir / "README.md"
    readme.write_text(
        "# Raw File Splits\n\n"
        "These splits prevent leakage by assigning whole original `.mat` files to one split before any windowing.\n\n"
        "- `train_files.csv`\n"
        "- `validation_files.csv`\n"
        "- `test_files.csv`\n\n"
        "Do not randomly window a single raw signal and then split those windows across train/test.\n",
        encoding="utf-8",
    )
    return written


def _audit_window_splits(splits_dir: Path) -> Dict[str, object]:
    summary = {}
    owners = {}
    for split in ("train", "validation", "test"):
        path = splits_dir / f"{split}.csv"
        if not path.exists():
            summary[split] = {"exists": False, "rows": 0, "source_files": []}
            continue
        with path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        source_files = sorted({row.get("source_file", "") for row in rows if row.get("source_file", "")})
        summary[split] = {"exists": True, "rows": len(rows), "source_files": source_files}
        for source_file in source_files:
            owners.setdefault(source_file, []).append(split)
    allowed_cross_split = {"Normal/Normal_0.mat": owners.get("Normal/Normal_0.mat", [])}
    leaks = {
        source_file: splits
        for source_file, splits in owners.items()
        if len(splits) > 1 and source_file != "Normal/Normal_0.mat"
    }
    return {"summary": summary, "fault_file_leaks": leaks, "allowed_cross_split": allowed_cross_split}


def _audit_report_md(report: Dict[str, object]) -> str:
    lines = [
        "# CWRU Data Audit",
        "",
        f"- Raw directory: `{report['raw_dir']}`",
        f"- Status: {report['status']}",
        f"- Primary channel for phase 1: {report['primary_channel']}",
        f"- Leakage policy: {report['leakage_policy']}",
        "",
        "## File Audit",
        "",
        "| File | Variables | DE | FE | BA | Sampling Hz | Signal lengths | Size bytes |",
        "|---|---|---|---|---|---:|---|---:|",
    ]
    for item in report["files"]:
        variable_names = ", ".join(var["name"] for var in item["variables"])
        channels = item["channels_present"]
        lines.append(
            f"| `{item['relative_path']}` | {variable_names} | {channels['DE']} | {channels['FE']} | {channels['BA']} | "
            f"{item['sampling_frequency_hz']} | {item['signal_lengths']} | {item['size_bytes']} |"
        )
    lines.extend(["", "## Raw File Splits", ""])
    for split, files in report["splits"].items():
        lines.append(f"### {split}")
        for file in files:
            lines.append(f"- `{file}`")
        lines.append("")
    lines.extend(["## Window Split Audit", ""])
    window_splits = report.get("window_splits", {})
    for split, item in window_splits.get("summary", {}).items():
        lines.append(
            f"- `{split}`: exists={item['exists']}, rows={item['rows']}, source_files={item['source_files']}"
        )
    lines.append(f"- Fault leakage across window splits: {window_splits.get('fault_file_leaks', {})}")
    lines.append(f"- Allowed cross-split normal windows: {window_splits.get('allowed_cross_split', {})}")
    lines.append("")
    if report["missing_files"]:
        lines.extend(["## Missing Files", ""])
        for file in report["missing_files"]:
            lines.append(f"- `{file}`")
    lines.extend(["## Limitations", ""])
    for item in report["limitations"]:
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    audit_cwru_raw()
