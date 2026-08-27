#!/usr/bin/env python3
"""Aggregate judge decisions into mean@k and train-seed uncertainty."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

GROUP_FIELDS = ("domain", "teacher", "student", "method", "r")


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_no}: {exc}") from exc


def as_score(value: object) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return float(value)
    raise ValueError(f"Judge score must be bool or 0/1, got {value!r}")


def summarize(records: Iterable[dict], k: int) -> List[dict]:
    by_seed: Dict[Tuple[str, ...], List[float]] = defaultdict(list)
    for record in records:
        scores = record.get("judge_scores")
        if not isinstance(scores, list) or len(scores) < k:
            raise ValueError(f"Each record needs at least {k} judge_scores")
        seed_key = tuple(str(record.get(field, "")) for field in GROUP_FIELDS) + (
            str(record.get("seed", "")),
        )
        by_seed[seed_key].extend(as_score(value) for value in scores[:k])

    grouped: Dict[Tuple[str, ...], List[float]] = defaultdict(list)
    for seed_key, scores in by_seed.items():
        grouped[seed_key[:-1]].append(statistics.fmean(scores))

    rows = []
    for group_key, seed_scores in sorted(grouped.items()):
        row = dict(zip(GROUP_FIELDS, group_key))
        row.update(
            {
                "num_seeds": len(seed_scores),
                f"mean@{k}": statistics.fmean(seed_scores),
                f"std@{k}": statistics.stdev(seed_scores) if len(seed_scores) > 1 else 0.0,
            }
        )
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--k", type=int, default=8)
    args = parser.parse_args()
    if args.k <= 0:
        raise ValueError("k must be positive")

    rows = summarize(read_jsonl(Path(args.input_file)), args.k)
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(GROUP_FIELDS) + ["num_seeds", f"mean@{args.k}", f"std@{args.k}"]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} groups to {output_path}")


if __name__ == "__main__":
    main()
