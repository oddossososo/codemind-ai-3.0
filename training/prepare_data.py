#!/usr/bin/env python3
"""Validate CodeMind JSONL training records; does not download or invent data."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path

CATEGORIES = {"natural_language", "general_intelligence", "coding", "geometry_dash", "safety_refusal"}
REQUIRED = {"text", "category", "source", "license"}

def validate(path: Path) -> tuple[int, Counter, list[str]]:
    counts: Counter = Counter()
    errors: list[str] = []
    total = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {line_no}: invalid JSON ({exc.msg})")
                continue
            if not isinstance(row, dict):
                errors.append(f"line {line_no}: each record must be an object")
                continue
            missing = REQUIRED - row.keys()
            if missing:
                errors.append(f"line {line_no}: missing {', '.join(sorted(missing))}")
                continue
            if not isinstance(row["text"], str) or not row["text"].strip():
                errors.append(f"line {line_no}: text must be a non-empty string")
                continue
            if row["category"] not in CATEGORIES:
                errors.append(f"line {line_no}: unknown category {row['category']!r}")
                continue
            if not isinstance(row["source"], str) or not row["source"].strip():
                errors.append(f"line {line_no}: source must be documented")
                continue
            if not isinstance(row["license"], str) or not row["license"].strip():
                errors.append(f"line {line_no}: license must be documented")
                continue
            counts[row["category"]] += 1
            total += 1
    return total, counts, errors

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    args = parser.parse_args()
    if not args.jsonl.is_file():
        parser.error(f"file not found: {args.jsonl}")
    total, counts, errors = validate(args.jsonl)
    print(f"Valid records: {total}")
    for category in sorted(CATEGORIES):
        print(f"  {category}: {counts[category]}")
    for error in errors[:100]:
        print(f"ERROR: {error}")
    if len(errors) > 100:
        print(f"... and {len(errors) - 100} more errors")
    return 1 if errors else 0

if __name__ == "__main__":
    raise SystemExit(main())
