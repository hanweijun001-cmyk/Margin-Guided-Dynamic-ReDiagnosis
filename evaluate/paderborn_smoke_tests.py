"""Smoke tests for Paderborn data preparation and split planning."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_parse_paderborn_measurement_name() -> None:
    from data.paderborn.audit_paderborn import parse_measurement_name

    parsed = parse_measurement_name("N15_M07_F10_KA01_1.mat")
    assert parsed["condition_code"] == "N15_M07_F10"
    assert parsed["bearing_code"] == "KA01"
    assert parsed["measurement_id"] == 1
    assert parsed["speed_rpm"] == 1500
    assert parsed["load_torque_nm"] == 0.7
    assert parsed["radial_force_n"] == 1000


def test_official_manifest_has_32_bearing_archives() -> None:
    from data.paderborn.download_paderborn import PADERBORN_MANIFEST

    codes = [item.bearing_code for item in PADERBORN_MANIFEST]
    assert len(codes) == 32
    assert len(set(codes)) == 32
    assert {"K001", "K006", "KA01", "KA30", "KB27", "KI21"}.issubset(set(codes))
    assert all(item.source_url.startswith("https://groups.uni-paderborn.de/kat/BearingDataCenter/") for item in PADERBORN_MANIFEST)


def test_split_plans_have_no_raw_file_leakage() -> None:
    from data.paderborn.create_splits import write_split_plan

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        audit = {
            "files": [
                {"relative_path": "K001/N15_M07_F10_K001_1.mat", "condition_code": "N15_M07_F10", "class_label": "healthy", "bearing_code": "K001"},
                {"relative_path": "K001/N09_M07_F10_K001_1.mat", "condition_code": "N09_M07_F10", "class_label": "healthy", "bearing_code": "K001"},
                {"relative_path": "KA01/N15_M07_F10_KA01_1.mat", "condition_code": "N15_M07_F10", "class_label": "outer_race", "bearing_code": "KA01"},
                {"relative_path": "KA01/N09_M07_F10_KA01_1.mat", "condition_code": "N09_M07_F10", "class_label": "outer_race", "bearing_code": "KA01"},
                {"relative_path": "KI01/N15_M07_F10_KI01_1.mat", "condition_code": "N15_M07_F10", "class_label": "inner_race", "bearing_code": "KI01"},
                {"relative_path": "KI01/N09_M07_F10_KI01_1.mat", "condition_code": "N09_M07_F10", "class_label": "inner_race", "bearing_code": "KI01"},
            ]
        }
        write_split_plan(audit, root / "splits", root / "results")

        owners = {}
        for csv_path in (root / "splits").glob("*.csv"):
            split_name = csv_path.stem
            for row in csv.DictReader(csv_path.open(newline="", encoding="utf-8")):
                owners.setdefault((csv_path.parent.name, row["relative_path"]), set()).add(split_name)
        assert all(len(splits) == 1 for splits in owners.values())


def main() -> None:
    tests = [
        test_parse_paderborn_measurement_name,
        test_official_manifest_has_32_bearing_archives,
        test_split_plans_have_no_raw_file_leakage,
    ]
    for test in tests:
        test()
    print(f"paderborn smoke tests passed: {len(tests)}")


if __name__ == "__main__":
    main()
