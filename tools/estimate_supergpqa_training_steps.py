#!/usr/bin/env python3
"""Estimate SuperGPQA SFT training steps under different settings."""

from __future__ import annotations

import argparse
import hashlib
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

from datasets import load_dataset


DATASET_ID = "m-a-p/SuperGPQA"


@dataclass
class SplitCount:
    train: int
    dev: int
    test: int


def normalize_name(text: str) -> str:
    return text.strip().lower().replace("_", " ")


def parse_int_list(text: str) -> List[int]:
    values = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        values.append(int(part))
    return values


def parse_float(text: str) -> float:
    if "/" in text:
        lhs, rhs = text.split("/", 1)
        return float(lhs) / float(rhs)
    return float(text)


def resolve_field_name(all_fields: Iterable[str], requested: str) -> str:
    all_fields = list(all_fields)
    target = normalize_name(requested)

    exact = [field for field in all_fields if normalize_name(field) == target]
    if exact:
        return exact[0]

    contains = [field for field in all_fields if target in normalize_name(field)]
    if len(contains) == 1:
        return contains[0]

    raise ValueError(f"Cannot resolve field '{requested}'. Available fields: {sorted(all_fields)}")


def assign_split(uuid_value: str, seed: int, train_ratio: float, dev_ratio: float) -> str:
    h = hashlib.md5(f"{uuid_value}|{seed}".encode("utf-8")).hexdigest()
    score = (int(h[:8], 16) % 10000) / 10000.0
    if score < train_ratio:
        return "train"
    if score < train_ratio + dev_ratio:
        return "dev"
    return "test"


def compute_split_count(field: str, seed: int, train_ratio: float, dev_ratio: float) -> SplitCount:
    ds = load_dataset(DATASET_ID, split="train")
    counts = {"train": 0, "dev": 0, "test": 0}
    for row in ds:
        if row["field"] != field:
            continue
        split = assign_split(row["uuid"], seed, train_ratio, dev_ratio)
        counts[split] += 1
    return SplitCount(train=counts["train"], dev=counts["dev"], test=counts["test"])


def estimate_steps_per_epoch(
    complete_count: int,
    response_count: int,
    global_batch_size: int,
    packing_enabled: bool,
    pack_factor: float,
) -> int:
    effective = complete_count * response_count
    if packing_enabled:
        effective = effective * pack_factor
    return max(1, math.ceil(effective / global_batch_size))


def format_table(headers: List[str], rows: List[List[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def join_line(parts: List[str]) -> str:
        return " | ".join(part.ljust(widths[i]) for i, part in enumerate(parts))

    lines = [join_line(headers), "-+-".join("-" * w for w in widths)]
    for row in rows:
        lines.append(join_line(row))
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Estimate SuperGPQA SFT train steps.")
    parser.add_argument("--field", type=str, default="Chemistry")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--dev-ratio", type=float, default=0.15)
    parser.add_argument(
        "--retention-rate",
        type=str,
        default="413/630",
        help="complete/train retention, supports float or a/b",
    )
    parser.add_argument("--retention-low", type=str, default="389/630")
    parser.add_argument("--retention-high", type=str, default="437/630")
    parser.add_argument("--pack-factor", type=float, default=1667 / 3304)
    parser.add_argument("--global-batch-sizes", type=str, default="64,32,16,8")
    parser.add_argument("--response-counts", type=str, default="1,2,4,8")
    parser.add_argument("--epochs", type=str, default="4,8")
    parser.add_argument("--packing", type=str, choices=["on", "off", "both"], default="both")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    ds = load_dataset(DATASET_ID, split="train")
    fields = sorted(set(ds["field"]))
    field = resolve_field_name(fields, args.field)

    split_count = compute_split_count(
        field=field,
        seed=args.seed,
        train_ratio=args.train_ratio,
        dev_ratio=args.dev_ratio,
    )

    retention = parse_float(args.retention_rate)
    retention_low = parse_float(args.retention_low)
    retention_high = parse_float(args.retention_high)

    complete_est = round(split_count.train * retention)
    complete_low = round(split_count.train * retention_low)
    complete_high = round(split_count.train * retention_high)

    gbs_list = parse_int_list(args.global_batch_sizes)
    response_counts = parse_int_list(args.response_counts)
    epoch_list = parse_int_list(args.epochs)

    if not gbs_list or not response_counts:
        raise ValueError("global-batch-sizes and response-counts cannot be empty")

    print(f"dataset: {DATASET_ID}")
    print(f"field: {field}")
    print(f"split(train/dev/test): {split_count.train}/{split_count.dev}/{split_count.test}")
    print(f"retention_rate: {retention:.4f}")
    print(f"complete_est: {complete_est} (range: {complete_low}~{complete_high})")
    print(f"pack_factor: {args.pack_factor:.4f}")
    print()

    packing_modes: List[Tuple[str, bool]]
    if args.packing == "both":
        packing_modes = [("pack_on", True), ("pack_off", False)]
    elif args.packing == "on":
        packing_modes = [("pack_on", True)]
    else:
        packing_modes = [("pack_off", False)]

    for mode_name, is_pack_on in packing_modes:
        headers = ["global_batch"] + [f"r{r}" for r in response_counts]
        rows: List[List[str]] = []
        for gbs in gbs_list:
            row = [str(gbs)]
            for r in response_counts:
                step = estimate_steps_per_epoch(
                    complete_count=complete_est,
                    response_count=r,
                    global_batch_size=gbs,
                    packing_enabled=is_pack_on,
                    pack_factor=args.pack_factor,
                )
                row.append(str(step))
            rows.append(row)

        print(f"[{mode_name}] estimated steps per epoch")
        print(format_table(headers, rows))
        print()

        headers_total = ["global_batch", "epoch"] + [f"r{r}" for r in response_counts]
        rows_total: List[List[str]] = []
        for gbs in gbs_list:
            for epoch in epoch_list:
                row = [str(gbs), str(epoch)]
                for r in response_counts:
                    spe = estimate_steps_per_epoch(
                        complete_count=complete_est,
                        response_count=r,
                        global_batch_size=gbs,
                        packing_enabled=is_pack_on,
                        pack_factor=args.pack_factor,
                    )
                    row.append(str(spe * epoch))
                rows_total.append(row)

        print(f"[{mode_name}] estimated total optimizer steps")
        print(format_table(headers_total, rows_total))
        print()


if __name__ == "__main__":
    main()
