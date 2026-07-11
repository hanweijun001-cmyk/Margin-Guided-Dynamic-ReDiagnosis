"""Download official Paderborn Bearing DataCenter archives.

This script only uses the official KAt Bearing DataCenter archive index:
https://groups.uni-paderborn.de/kat/BearingDataCenter/
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List


OFFICIAL_BASE = "https://groups.uni-paderborn.de/kat/BearingDataCenter"


@dataclass(frozen=True)
class PaderbornArchive:
    bearing_code: str
    file_name: str
    damage_group: str
    class_label: str
    damage_origin: str
    damage_component: str
    source_url: str


def _archive(code: str, group: str, label: str, origin: str, component: str) -> PaderbornArchive:
    return PaderbornArchive(
        bearing_code=code,
        file_name=f"{code}.rar",
        damage_group=group,
        class_label=label,
        damage_origin=origin,
        damage_component=component,
        source_url=f"{OFFICIAL_BASE}/{code}.rar",
    )


PADERBORN_MANIFEST: List[PaderbornArchive] = [
    *[_archive(code, "healthy", "healthy", "healthy", "none") for code in ("K001", "K002", "K003", "K004", "K005", "K006")],
    *[
        _archive(code, "artificial", "outer_race", "artificial", "OR")
        for code in ("KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09")
    ],
    *[_archive(code, "artificial", "inner_race", "artificial", "IR") for code in ("KI01", "KI03", "KI05", "KI07", "KI08")],
    *[_archive(code, "real", "outer_race", "real", "OR") for code in ("KA04", "KA15", "KA16", "KA22", "KA30")],
    _archive("KB23", "real", "inner_race", "real", "IR(+OR)"),
    _archive("KB24", "real", "inner_race", "real", "IR(+OR)"),
    _archive("KB27", "real", "outer_race", "real", "OR+IR"),
    *[_archive(code, "real", "inner_race", "real", "IR") for code in ("KI04", "KI14", "KI16", "KI17", "KI18", "KI21")],
]


def download_paderborn(
    raw_dir: str | Path = "data/paderborn/raw",
    results_dir: str | Path = "results/paderborn",
    codes: Iterable[str] | None = None,
    extract: bool = True,
) -> Dict[str, object]:
    raw_dir = Path(raw_dir)
    archive_dir = raw_dir / "archives"
    results_dir = Path(results_dir)
    archive_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    selected_codes = set(codes) if codes else {item.bearing_code for item in PADERBORN_MANIFEST}
    manifest = [item for item in PADERBORN_MANIFEST if item.bearing_code in selected_codes]
    extractor = find_extractor() if extract else None
    records = []
    failures = []

    for item in manifest:
        target = archive_dir / item.file_name
        record = asdict(item)
        record["target_path"] = str(target)
        try:
            if target.exists() and target.stat().st_size > 0:
                record["download_status"] = "exists"
            else:
                _download_file(item.source_url, target)
                record["download_status"] = "downloaded"
            record["size_bytes"] = target.stat().st_size
            if extract:
                if extractor is None:
                    record["extract_status"] = "skipped_no_extractor"
                else:
                    extract_archive(target, raw_dir / item.bearing_code, extractor)
                    record["extract_status"] = "extracted"
            else:
                record["extract_status"] = "disabled"
        except Exception as exc:
            record["download_status"] = record.get("download_status", "failed")
            record["extract_status"] = record.get("extract_status", "not_attempted")
            record["error"] = f"{type(exc).__name__}: {exc}"
            failures.append(record)
        records.append(record)

    report = {
        "source_policy": "official Paderborn KAt Bearing DataCenter only; no mirrors, Kaggle, processed archives, or unknown packages",
        "official_index": f"{OFFICIAL_BASE}/",
        "selected_count": len(manifest),
        "archive_count_total": len(PADERBORN_MANIFEST),
        "extractor": extractor,
        "files": records,
        "success": not failures,
        "failures": failures,
        "manual_action_required": extract and extractor is None,
    }
    (results_dir / "data_download_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (results_dir / "data_download_report.md").write_text(download_report_md(report), encoding="utf-8")
    if failures:
        failed = ", ".join(f"{item['bearing_code']} ({item['source_url']})" for item in failures)
        raise RuntimeError(f"Official Paderborn download failed for: {failed}")
    return report


def _download_file(url: str, target: Path) -> None:
    tmp = target.with_suffix(target.suffix + ".tmp")
    request = urllib.request.Request(url, headers={"User-Agent": "AdaptiveDiagnosis/Paderborn official download"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}")
            with tmp.open("wb") as handle:
                shutil.copyfileobj(response, handle)
    except Exception:
        if platform.system().lower() != "windows":
            raise
        download_with_powershell(url, tmp)
    if tmp.stat().st_size <= 0:
        raise RuntimeError(f"Downloaded empty file from {url}")
    tmp.replace(target)


def download_with_powershell(url: str, target: Path) -> None:
    command = [
        "powershell",
        "-NoProfile",
        "-Command",
        (
            "$ProgressPreference='SilentlyContinue'; "
            f"Invoke-WebRequest -Uri {json.dumps(url)} -OutFile {json.dumps(str(target))} "
            "-UseBasicParsing -TimeoutSec 120"
        ),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "PowerShell download failed")


def find_extractor() -> str | None:
    for candidate in ("7z", "7za", "unar", "unrar", "tar"):
        path = shutil.which(candidate)
        if path:
            return path
    return None


def extract_archive(archive_path: Path, output_dir: Path, extractor: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    tool = Path(extractor).name.lower()
    if tool.startswith("7z") or tool.startswith("7za"):
        command = [extractor, "x", "-y", f"-o{output_dir}", str(archive_path)]
    elif tool == "unar":
        command = [extractor, "-quiet", "-o", str(output_dir), str(archive_path)]
    elif tool == "unrar":
        command = [extractor, "x", "-o+", str(archive_path), str(output_dir)]
    elif tool in {"tar", "tar.exe"}:
        command = [extractor, "-xf", str(archive_path), "-C", str(output_dir)]
    else:
        raise RuntimeError(f"Unsupported extractor: {extractor}")
    result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or f"{tool} failed")


def download_report_md(report: Dict[str, object]) -> str:
    lines = [
        "# Paderborn Data Download Report",
        "",
        f"- Source policy: {report['source_policy']}",
        f"- Official index: {report['official_index']}",
        f"- Selected archives: {report['selected_count']} / {report['archive_count_total']}",
        f"- Extractor: {report['extractor'] or 'not available'}",
        "",
        "## Archives",
        "",
        "| Bearing | Group | Class | Origin | Component | Status | Extract | Size bytes |",
        "|---|---|---|---|---|---|---|---:|",
    ]
    for item in report["files"]:
        lines.append(
            f"| {item['bearing_code']} | {item['damage_group']} | {item['class_label']} | {item['damage_origin']} | "
            f"{item['damage_component']} | {item.get('download_status', '')} | {item.get('extract_status', '')} | {item.get('size_bytes', '')} |"
        )
    if report["manual_action_required"]:
        lines.extend(
            [
                "",
                "## Manual Action Required",
                "",
                "Archives were downloaded, but no `.rar` extractor was found on PATH.",
                "Install 7-Zip/unar/unrar or extract each official archive under `data/paderborn/raw/<bearing_code>/`, then run:",
                "",
                "```powershell",
                "python data\\paderborn\\audit_paderborn.py",
                "python data\\paderborn\\create_splits.py",
                "```",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/paderborn/raw")
    parser.add_argument("--results-dir", default="results/paderborn")
    parser.add_argument("--codes", nargs="*", default=None, help="Optional subset of bearing codes, e.g. K001 KA01 KI01.")
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args()
    download_paderborn(args.raw_dir, args.results_dir, args.codes, extract=not args.no_extract)


if __name__ == "__main__":
    main()
