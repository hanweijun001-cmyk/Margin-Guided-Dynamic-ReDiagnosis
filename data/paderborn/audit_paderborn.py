"""Audit raw Paderborn `.mat` files before any training."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
from scipy.io import loadmat

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.paderborn.download_paderborn import PADERBORN_MANIFEST


SAMPLING_FREQUENCY_HZ = 64000
OPERATING_CONDITIONS = {
    "N15_M07_F10": {"condition_id": 0, "speed_rpm": 1500, "load_torque_nm": 0.7, "radial_force_n": 1000},
    "N09_M07_F10": {"condition_id": 1, "speed_rpm": 900, "load_torque_nm": 0.7, "radial_force_n": 1000},
    "N15_M01_F10": {"condition_id": 2, "speed_rpm": 1500, "load_torque_nm": 0.1, "radial_force_n": 1000},
    "N15_M07_F04": {"condition_id": 3, "speed_rpm": 1500, "load_torque_nm": 0.7, "radial_force_n": 400},
}
MEASUREMENT_RE = re.compile(r"^(?P<condition>N\d{2}_M\d{2}_F\d{2})_(?P<bearing>[A-Z]{1,2}\d{2,3})_(?P<measurement>\d+)\.mat$")


def audit_paderborn(raw_dir: str | Path = "data/paderborn/raw", results_dir: str | Path = "results/paderborn") -> Dict[str, object]:
    raw_dir = Path(raw_dir)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    archives = sorted((raw_dir / "archives").glob("*.rar")) if (raw_dir / "archives").exists() else []
    mat_files = sorted(path for path in raw_dir.rglob("*.mat") if "archives" not in path.parts)
    records = []
    unreadable = []
    for path in mat_files:
        try:
            records.append(audit_mat_file(path, raw_dir))
        except Exception as exc:
            parsed = safe_parse_measurement_name(path.name)
            record = {
                "relative_path": path.relative_to(raw_dir).as_posix(),
                "file_name": path.name,
                **parsed,
                "readable": False,
                "read_error": f"{type(exc).__name__}: {exc}",
                "size_bytes": path.stat().st_size,
            }
            records.append(record)
            unreadable.append(record)

    expected_codes = {item.bearing_code for item in PADERBORN_MANIFEST}
    observed_codes = {item.get("bearing_code") for item in records if item.get("bearing_code")}
    archive_codes = {path.stem for path in archives}
    report = {
        "raw_dir": str(raw_dir),
        "source_policy": "official Paderborn KAt Bearing DataCenter only",
        "archive_count": len(archives),
        "mat_file_count": len(mat_files),
        "readable_file_count": sum(1 for item in records if item.get("readable")),
        "unreadable_file_count": len(unreadable),
        "expected_bearing_count": len(expected_codes),
        "observed_bearing_count": len(observed_codes),
        "downloaded_archive_codes": sorted(archive_codes),
        "observed_bearing_codes": sorted(code for code in observed_codes if code),
        "missing_bearing_codes": sorted(expected_codes - observed_codes),
        "operating_conditions": OPERATING_CONDITIONS,
        "sampling_frequency_hz": SAMPLING_FREQUENCY_HZ,
        "files": records,
        "status": "complete" if len(observed_codes) == len(expected_codes) and not unreadable else "incomplete",
        "notes": [
            "No training was run.",
            "Audit is based on extracted `.mat` files; `.rar` archives alone are not treated as readable signal files.",
            "Signal length and channel names are read from each Matlab file when possible.",
        ],
    }
    (results_dir / "data_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (results_dir / "data_audit.md").write_text(audit_report_md(report), encoding="utf-8")
    return report


def parse_measurement_name(file_name: str) -> Dict[str, Any]:
    match = MEASUREMENT_RE.match(file_name)
    if not match:
        raise ValueError(f"Unexpected Paderborn measurement name: {file_name}")
    condition_code = match.group("condition")
    condition = OPERATING_CONDITIONS.get(condition_code)
    if condition is None:
        raise ValueError(f"Unknown operating condition code: {condition_code}")
    bearing_code = match.group("bearing")
    metadata = bearing_metadata(bearing_code)
    return {
        "condition_code": condition_code,
        "bearing_code": bearing_code,
        "measurement_id": int(match.group("measurement")),
        **condition,
        **metadata,
    }


def safe_parse_measurement_name(file_name: str) -> Dict[str, Any]:
    try:
        return parse_measurement_name(file_name)
    except ValueError:
        return {
            "condition_code": None,
            "bearing_code": None,
            "measurement_id": None,
            "speed_rpm": None,
            "load_torque_nm": None,
            "radial_force_n": None,
            "damage_group": None,
            "class_label": None,
            "damage_origin": None,
            "damage_component": None,
        }


def bearing_metadata(bearing_code: str) -> Dict[str, str]:
    for item in PADERBORN_MANIFEST:
        if item.bearing_code == bearing_code:
            return {
                "damage_group": item.damage_group,
                "class_label": item.class_label,
                "damage_origin": item.damage_origin,
                "damage_component": item.damage_component,
            }
    return {"damage_group": "unknown", "class_label": "unknown", "damage_origin": "unknown", "damage_component": "unknown"}


def audit_mat_file(path: Path, raw_dir: Path) -> Dict[str, Any]:
    parsed = parse_measurement_name(path.name)
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    variables = []
    channels = []
    numeric_arrays = []
    for key, value in mat.items():
        if key.startswith("__"):
            continue
        variables.append({"name": key, "summary": summarize_value(value)})
        numeric_arrays.extend(collect_numeric_arrays(value, key))
        channels.extend(collect_channels(value, key))
    signal_lengths = sorted({item["length"] for item in numeric_arrays if item["length"] is not None}, reverse=True)
    channel_names = sorted({item["name"] for item in channels if item.get("name") and str(item.get("name")) != "[]"})
    if not channel_names:
        channel_names = infer_channel_names([item["path"] for item in numeric_arrays])
    return {
        "relative_path": path.relative_to(raw_dir).as_posix(),
        "file_name": path.name,
        **parsed,
        "sampling_frequency_hz": SAMPLING_FREQUENCY_HZ,
        "size_bytes": path.stat().st_size,
        "variables": variables,
        "channel_names": channel_names,
        "signal_lengths": signal_lengths[:10],
        "numeric_arrays": numeric_arrays[:50],
        "readable": True,
    }


def summarize_value(value: Any) -> Dict[str, Any]:
    arr = np.asarray(value)
    return {"type": type(value).__name__, "shape": list(arr.shape), "dtype": str(arr.dtype)}


def collect_numeric_arrays(value: Any, path: str, depth: int = 0) -> List[Dict[str, Any]]:
    if depth > 5:
        return []
    arrays: List[Dict[str, Any]] = []
    arr = np.asarray(value)
    if np.issubdtype(arr.dtype, np.number) and arr.size:
        arrays.append({"path": path, "shape": list(arr.shape), "dtype": str(arr.dtype), "length": int(arr.size)})
        return arrays
    if hasattr(value, "_fieldnames"):
        for field in value._fieldnames:
            arrays.extend(collect_numeric_arrays(getattr(value, field), f"{path}.{field}", depth + 1))
    elif isinstance(value, np.ndarray) and value.dtype == object:
        for index, item in enumerate(value.flat[:20]):
            arrays.extend(collect_numeric_arrays(item, f"{path}[{index}]", depth + 1))
    return arrays


def collect_channels(value: Any, path: str, depth: int = 0) -> List[Dict[str, Any]]:
    if depth > 5:
        return []
    channels: List[Dict[str, Any]] = []
    if hasattr(value, "_fieldnames"):
        fields = set(value._fieldnames)
        if {"Name", "Data"}.issubset(fields):
            name = getattr(value, "Name")
            data = np.asarray(getattr(value, "Data"))
            channels.append({"path": path, "name": str(name), "length": int(data.size), "shape": list(data.shape)})
        for field in value._fieldnames:
            channels.extend(collect_channels(getattr(value, field), f"{path}.{field}", depth + 1))
    elif isinstance(value, np.ndarray) and value.dtype == object:
        for index, item in enumerate(value.flat[:50]):
            channels.extend(collect_channels(item, f"{path}[{index}]", depth + 1))
    return channels


def infer_channel_names(paths: Iterable[str]) -> List[str]:
    candidates = []
    for path in paths:
        lowered = path.lower()
        for token in ("acc", "vibration", "current", "phase", "speed", "torque", "force", "temp"):
            if token in lowered:
                candidates.append(token)
    return sorted(set(candidates))


def audit_report_md(report: Dict[str, Any]) -> str:
    lines = [
        "# Paderborn Data Audit",
        "",
        f"- Raw directory: `{report['raw_dir']}`",
        f"- Status: {report['status']}",
        f"- Archive count: {report['archive_count']}",
        f"- `.mat` file count: {report['mat_file_count']}",
        f"- Readable files: {report['readable_file_count']}",
        f"- Unreadable files: {report['unreadable_file_count']}",
        f"- Sampling frequency: {report['sampling_frequency_hz']} Hz",
        "",
        "## Operating Conditions",
        "",
        "| Condition | Speed rpm | Load torque Nm | Radial force N |",
        "|---|---:|---:|---:|",
    ]
    for code, item in report["operating_conditions"].items():
        lines.append(f"| {code} | {item['speed_rpm']} | {item['load_torque_nm']} | {item['radial_force_n']} |")
    lines.extend(
        [
            "",
            "## Dataset Status",
            "",
            f"- Expected bearing states: {report['expected_bearing_count']}",
            f"- Observed bearing states from `.mat`: {report['observed_bearing_count']}",
            f"- Downloaded archive codes: {report['downloaded_archive_codes']}",
            f"- Missing bearing codes from extracted `.mat`: {report['missing_bearing_codes']}",
            "",
            "## File Audit",
            "",
            "| File | Condition | Bearing | Class | Origin | Component | Speed | Load | Force | Channels | Signal lengths | Readable | Size bytes |",
            "|---|---|---|---|---|---|---:|---:|---:|---|---|---|---:|",
        ]
    )
    for item in report["files"]:
        lines.append(
            f"| `{item['relative_path']}` | {item.get('condition_code')} | {item.get('bearing_code')} | {item.get('class_label')} | "
            f"{item.get('damage_origin')} | {item.get('damage_component')} | {item.get('speed_rpm')} | {item.get('load_torque_nm')} | "
            f"{item.get('radial_force_n')} | {item.get('channel_names', [])} | {item.get('signal_lengths', [])} | "
            f"{item.get('readable')} | {item.get('size_bytes')} |"
        )
    if report["status"] != "complete":
        lines.extend(
            [
                "",
                "## Incomplete Audit Notice",
                "",
                "Do not train yet. Stage 1 requires extracted, readable `.mat` files from the official Paderborn archives.",
            ]
        )
    lines.extend(["", "## Notes", ""])
    for note in report["notes"]:
        lines.append(f"- {note}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/paderborn/raw")
    parser.add_argument("--results-dir", default="results/paderborn")
    args = parser.parse_args()
    audit_paderborn(args.raw_dir, args.results_dir)


if __name__ == "__main__":
    main()
