"""Audit the files in data/raw without modifying them and write docs/01_raw_data_audit.md."""

import sys
from pathlib import Path

from pdm.data.audit_report import render_report
from pdm.data.schemas import RawDataError

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
REPORT = ROOT / "docs" / "01_raw_data_audit.md"


def main() -> int:
    try:
        report = render_report(RAW_DIR)
    except RawDataError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    REPORT.write_text(report, encoding="utf-8", newline="\n")
    print(f"Report written to {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
