"""Create leakage-aware Paderborn raw-file split plans."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.paderborn.audit_paderborn import audit_paderborn


IN_CONDITION_CODE = "N15_M07_F10"
CROSS_TRAIN_CONDITIONS = {"N15_M07_F10", "N15_M01_F10"}
CROSS_VALIDATION_CONDITIONS = {"N15_M07_F04"}
CROSS_TEST_CONDITIONS = {"N09_M07_F10"}


def create_paderborn_splits(
    audit_path: str | Path = "results/paderborn/data_audit.json",
    splits_dir: str | Path = "data/paderborn/splits",
    results_dir: str | Path = "results/paderborn",
) -> Dict[str, object]:
    audit_path = Path(audit_path)
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    else:
        audit = audit_paderborn()
    return write_split_plan(audit, Path(splits_dir), Path(results_dir))


def write_split_plan(audit: Dict[str, object], splits_dir: Path, results_dir: Path) -> Dict[str, object]:
    splits_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    excluded_files = [item for item in audit.get("files", []) if not item.get("readable", True)]
    files = [item for item in audit.get("files", []) if item.get("readable", True)]
    in_condition = make_in_condition_split(files, IN_CONDITION_CODE)
    cross_condition = make_cross_condition_split(files)
    plans = {"in_condition": in_condition, "cross_condition": cross_condition}
    for name, plan in plans.items():
        plan_dir = splits_dir / name
        plan_dir.mkdir(parents=True, exist_ok=True)
        for split, rows in plan.items():
            write_split_csv(plan_dir / f"{split}_files.csv", rows)
    report = {
        "split_root": str(splits_dir),
        "raw_file_leakage": leakage_report(plans),
        "plans": {
            name: {split: [row["relative_path"] for row in rows] for split, rows in plan.items()}
            for name, plan in plans.items()
        },
        "policies": {
            "in_condition": f"Use only operating condition {IN_CONDITION_CODE}; split different raw measurement files into train/validation/test by measurement id.",
            "cross_condition": "Train/validation/test use disjoint operating-condition codes to test condition generalization.",
        },
        "excluded_unreadable_files": [
            {"relative_path": item.get("relative_path"), "read_error": item.get("read_error")}
            for item in excluded_files
        ],
    }
    (results_dir / "split_strategy.md").write_text(split_strategy_md(report), encoding="utf-8")
    (splits_dir / "README.md").write_text(split_readme_md(report), encoding="utf-8")
    return report


def make_in_condition_split(files: List[Dict[str, object]], condition_code: str) -> Dict[str, List[Dict[str, object]]]:
    selected = [item for item in files if item.get("condition_code") == condition_code]
    return {
        "train": sorted([item for item in selected if int(item.get("measurement_id") or 0) <= 12], key=sort_key),
        "validation": sorted([item for item in selected if 13 <= int(item.get("measurement_id") or 0) <= 16], key=sort_key),
        "test": sorted([item for item in selected if int(item.get("measurement_id") or 0) >= 17], key=sort_key),
    }


def make_cross_condition_split(files: List[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    return {
        "train": sorted([item for item in files if item.get("condition_code") in CROSS_TRAIN_CONDITIONS], key=sort_key),
        "validation": sorted([item for item in files if item.get("condition_code") in CROSS_VALIDATION_CONDITIONS], key=sort_key),
        "test": sorted([item for item in files if item.get("condition_code") in CROSS_TEST_CONDITIONS], key=sort_key),
    }


def sort_key(item: Dict[str, object]) -> tuple:
    return (str(item.get("class_label")), str(item.get("bearing_code")), str(item.get("condition_code")), int(item.get("measurement_id") or 0))


def write_split_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    fields = [
        "relative_path",
        "condition_code",
        "bearing_code",
        "class_label",
        "damage_origin",
        "damage_component",
        "measurement_id",
        "speed_rpm",
        "load_torque_nm",
        "radial_force_n",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def leakage_report(plans: Dict[str, Dict[str, List[Dict[str, object]]]]) -> Dict[str, object]:
    report = {}
    for name, plan in plans.items():
        owners = {}
        for split, rows in plan.items():
            for row in rows:
                owners.setdefault(row["relative_path"], []).append(split)
        leaks = {file: splits for file, splits in owners.items() if len(splits) > 1}
        report[name] = {"has_raw_file_leakage": bool(leaks), "leaks": leaks}
    return report


def split_strategy_md(report: Dict[str, object]) -> str:
    lines = [
        "# Paderborn Split Strategy",
        "",
        "No random window mixing is used at this stage. All split files record original `.mat` files.",
        "",
        "## Policies",
        "",
    ]
    for name, policy in report["policies"].items():
        leakage = report["raw_file_leakage"][name]
        lines.append(f"### {name}")
        lines.append(f"- Policy: {policy}")
        lines.append(f"- Raw-file leakage: {leakage['has_raw_file_leakage']}")
        lines.append("")
        for split, files in report["plans"][name].items():
            lines.append(f"#### {split}")
            if not files:
                lines.append("- No readable files available yet.")
            for file in files:
                lines.append(f"- `{file}`")
            lines.append("")
    if report["excluded_unreadable_files"]:
        lines.extend(["## Excluded Unreadable Files", ""])
        for item in report["excluded_unreadable_files"]:
            lines.append(f"- `{item['relative_path']}`: {item['read_error']}")
        lines.append("")
    return "\n".join(lines)


def split_readme_md(report: Dict[str, object]) -> str:
    return (
        "# Paderborn Splits\n\n"
        "This directory contains raw-file split plans for the Paderborn Dataset Pilot.\n\n"
        "- `in_condition/`: same operating condition, separate raw files by measurement id.\n"
        "- `cross_condition/`: train/validation/test use disjoint operating-condition codes.\n\n"
        "Check `results/paderborn/split_strategy.md` before training.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-path", default="results/paderborn/data_audit.json")
    parser.add_argument("--splits-dir", default="data/paderborn/splits")
    parser.add_argument("--results-dir", default="results/paderborn")
    args = parser.parse_args()
    create_paderborn_splits(args.audit_path, args.splits_dir, args.results_dir)


if __name__ == "__main__":
    main()
