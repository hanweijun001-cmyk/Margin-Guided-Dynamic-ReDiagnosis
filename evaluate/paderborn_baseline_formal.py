"""Formal Paderborn baseline entry point.

This is a thin alias around the verified Paderborn baseline pipeline. It does
not run Dynamic Router or adaptive inference.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate.paderborn_baseline_sanity import main


if __name__ == "__main__":
    main()
