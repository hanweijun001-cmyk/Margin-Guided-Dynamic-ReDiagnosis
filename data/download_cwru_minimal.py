"""Download the minimal official CWRU subset for phase-1 validation."""

from __future__ import annotations

import json
import shutil
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List


OFFICIAL_BASE = "https://engineering.case.edu/sites/default/files"


@dataclass(frozen=True)
class CWRUFile:
    label: str
    category: str
    filename: str
    source_id: str
    source_url: str
    notes: str


MINIMAL_MANIFEST: List[CWRUFile] = [
    CWRUFile("Normal_0", "Normal", "Normal_0.mat", "97", f"{OFFICIAL_BASE}/97.mat", "Normal baseline, 0 HP."),
    CWRUFile("IR007", "InnerRace", "IR007.mat", "105", f"{OFFICIAL_BASE}/105.mat", "12k DE, 0.007 inch, 0 HP."),
    CWRUFile("IR014", "InnerRace", "IR014.mat", "169", f"{OFFICIAL_BASE}/169.mat", "12k DE, 0.014 inch, 0 HP."),
    CWRUFile("IR021", "InnerRace", "IR021.mat", "209", f"{OFFICIAL_BASE}/209.mat", "12k DE, 0.021 inch, 0 HP."),
    CWRUFile("B007", "Ball", "B007.mat", "118", f"{OFFICIAL_BASE}/118.mat", "12k DE, 0.007 inch, 0 HP."),
    CWRUFile("B014", "Ball", "B014.mat", "185", f"{OFFICIAL_BASE}/185.mat", "12k DE, 0.014 inch, 0 HP."),
    CWRUFile("B021", "Ball", "B021.mat", "222", f"{OFFICIAL_BASE}/222.mat", "12k DE, 0.021 inch, 0 HP."),
    CWRUFile(
        "OR007",
        "OuterRace",
        "OR007.mat",
        "130",
        f"{OFFICIAL_BASE}/130.mat",
        "12k DE, 0.007 inch, 0 HP, centered @6:00.",
    ),
    CWRUFile(
        "OR014",
        "OuterRace",
        "OR014.mat",
        "197",
        f"{OFFICIAL_BASE}/197.mat",
        "12k DE, 0.014 inch, 0 HP, centered @6:00.",
    ),
    CWRUFile(
        "OR021",
        "OuterRace",
        "OR021.mat",
        "234",
        f"{OFFICIAL_BASE}/234.mat",
        "12k DE, 0.021 inch, 0 HP, centered @6:00.",
    ),
]


def download_minimal_cwru(raw_dir: str | Path = "data/raw", results_dir: str | Path = "results") -> Dict[str, object]:
    raw_dir = Path(raw_dir)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    records = []
    failures = []
    for item in MINIMAL_MANIFEST:
        target_dir = raw_dir / item.category
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / item.filename
        record = asdict(item)
        record["target_path"] = str(target)
        record["official_domain"] = "engineering.case.edu"
        try:
            if target.exists() and target.stat().st_size > 0:
                record["status"] = "exists"
            else:
                _download_file(item.source_url, target)
                record["status"] = "downloaded"
            record["size_bytes"] = target.stat().st_size
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = f"{type(exc).__name__}: {exc}"
            failures.append(record)
        records.append(record)

    report = {
        "source_policy": "official CWRU Bearing Data Center only; no mirrors, Kaggle, processed archives, or unknown packages",
        "source_pages": [
            "https://engineering.case.edu/bearingdatacenter/download-data-file",
            "https://engineering.case.edu/bearingdatacenter/normal-baseline-data",
            "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
        ],
        "files": records,
        "success": not failures,
        "failures": failures,
    }
    (results_dir / "data_download_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (results_dir / "data_download_report.md").write_text(_download_report_md(report), encoding="utf-8")
    if failures:
        failed = ", ".join(f"{item['label']} ({item['source_url']})" for item in failures)
        raise RuntimeError(f"Official download failed for: {failed}")
    return report


def _download_file(url: str, target: Path) -> None:
    tmp = target.with_suffix(target.suffix + ".tmp")
    request = urllib.request.Request(url, headers={"User-Agent": "AdaptiveDiagnosis/phase1 official CWRU download"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content_type = response.headers.get("Content-Type", "")
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        with tmp.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    if tmp.stat().st_size <= 0:
        raise RuntimeError(f"Downloaded empty file from {url} ({content_type})")
    tmp.replace(target)


def _download_report_md(report: Dict[str, object]) -> str:
    lines = [
        "# CWRU Data Download Report",
        "",
        f"- Source policy: {report['source_policy']}",
        "- Official pages:",
    ]
    for page in report["source_pages"]:
        lines.append(f"  - {page}")
    lines.extend(["", "## Files", ""])
    lines.append("| Label | Category | Source ID | Target | Status | Size (bytes) | Notes |")
    lines.append("|---|---|---:|---|---|---:|---|")
    for item in report["files"]:
        lines.append(
            "| {label} | {category} | {source_id} | `{target_path}` | {status} | {size_bytes} | {notes} |".format(
                label=item["label"],
                category=item["category"],
                source_id=item["source_id"],
                target_path=item["target_path"],
                status=item["status"],
                size_bytes=item.get("size_bytes", ""),
                notes=item["notes"],
            )
        )
    if report["failures"]:
        lines.extend(["", "## Manual Download Required", ""])
        for item in report["failures"]:
            lines.append(f"- {item['label']}: {item['source_url']} -> `{item['target_path']}`")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    download_minimal_cwru()
