"""Run with python -m student_success from the project root."""

import argparse
import hashlib
import json
from pathlib import Path

from .analysis import summarize
from .data import SHA256, clean_csv, uci_csv
from .plots import render
from .training import compare
from .validation import validate


def run(content: bytes, root: Path) -> None:
    data = clean_csv(content)
    audit = validate(data)
    audit["source_sha256"] = hashlib.sha256(content).hexdigest()
    audit["verified_uci_release"] = audit["source_sha256"] == SHA256

    scores, classes, matrices, split_audit = compare(data)
    audit.update(split_audit)
    tables = summarize(data)
    tables.update(metrics=scores, per_class=classes, confusion_matrices=matrices)

    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    processed = root / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    data.to_csv(processed / "academic_success_clean.csv", index=False, lineterminator="\n")
    for name, table in tables.items():
        table.to_csv(reports / f"{name}.csv", index=False, float_format="%.8f", lineterminator="\n")
    (reports / "audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    render(tables, reports / "figures")

    print(f"Validated {len(data):,} rows and {data.shape[1]} columns.")
    print("Review flags", audit["review_flags"])
    print(scores.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Reports saved in {reports}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the student success analysis.")
    parser.add_argument("--input", type=Path, help="Local semicolon CSV instead of UCI download")
    parser.add_argument(
        "--output", type=Path, default=Path("."), help="Root for data/ and reports/"
    )
    args = parser.parse_args()
    content = args.input.read_bytes() if args.input else uci_csv(args.output / "data/raw/data.csv")
    run(content, args.output)


if __name__ == "__main__":
    main()
