#!/usr/bin/env python3
"""Aggregate latest gbench summary metrics from tag directories."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate gbench summary tables.")
    parser.add_argument("--base-dir", type=str, required=True, help="gbench base output directory")
    parser.add_argument(
        "--csv-out",
        type=str,
        default="",
        help="output csv path (default: <base-dir>/summary_all_checkpoints.csv)",
    )
    parser.add_argument(
        "--md-out",
        type=str,
        default="",
        help="output markdown path (default: <base-dir>/summary_all_checkpoints.md)",
    )
    return parser.parse_args()


def latest_timestamp_dir(tag_dir: Path) -> Path | None:
    candidates = [p for p in tag_dir.iterdir() if p.is_dir() and p.name.startswith("20")]
    if not candidates:
        return None
    return sorted(candidates)[-1]


def read_summary_row(summary_csv: Path) -> dict | None:
    if not summary_csv.exists():
        return None
    with summary_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    return rows[0]


def filter_legacy_tags(tag_dirs: list[Path]) -> list[Path]:
    """Drop plain rX tags when rX_hf-* tags exist."""
    names = {p.name for p in tag_dirs}
    filtered: list[Path] = []

    for tag_dir in tag_dirs:
        name = tag_dir.name
        if re.fullmatch(r"r\d+", name):
            prefix = f"{name}_hf-"
            if any(other.startswith(prefix) for other in names):
                continue
        filtered.append(tag_dir)

    return filtered


def write_csv(rows: list[dict], path: Path) -> None:
    headers = ["tag", "timestamp", "model", "pass@1", "pass@8", "all@8", "summary_csv"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: list[dict], path: Path) -> None:
    lines = [
        "| tag | timestamp | model | pass@1 | pass@8 | all@8 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {tag} | {timestamp} | {model} | {pass@1} | {pass@8} | {all@8} |".format(**row)
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_dir).expanduser().resolve()
    if not base_dir.exists():
        raise FileNotFoundError(f"Base directory not found: {base_dir}")

    csv_out = Path(args.csv_out).expanduser().resolve() if args.csv_out else base_dir / "summary_all_checkpoints.csv"
    md_out = Path(args.md_out).expanduser().resolve() if args.md_out else base_dir / "summary_all_checkpoints.md"

    rows: list[dict] = []
    tag_dirs = sorted([p for p in base_dir.iterdir() if p.is_dir()])
    tag_dirs = filter_legacy_tags(tag_dirs)

    for tag_dir in tag_dirs:
        ts_dir = latest_timestamp_dir(tag_dir)
        if ts_dir is None:
            continue
        summary_csv = ts_dir / "summary" / "summary.csv"
        row = read_summary_row(summary_csv)
        if row is None:
            continue
        rows.append(
            {
                "tag": tag_dir.name,
                "timestamp": ts_dir.name,
                "model": row.get("model", ""),
                "pass@1": row.get("pass@1", ""),
                "pass@8": row.get("pass@8", ""),
                "all@8": row.get("all@8", ""),
                "summary_csv": str(summary_csv),
            }
        )

    write_csv(rows, csv_out)
    write_markdown(rows, md_out)

    print(f"rows: {len(rows)}")
    print(f"csv: {csv_out}")
    print(f"md: {md_out}")


if __name__ == "__main__":
    main()
