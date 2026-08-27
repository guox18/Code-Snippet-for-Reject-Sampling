#!/usr/bin/env python3
"""Prepare SuperGPQA domain splits for RFT and evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from datasets import load_dataset

DATASET_ID = "m-a-p/SuperGPQA"
DATASET_REVISION = "4430d4458112c7d4497fdcf94d7cc223313d6acf"


def slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return slug.lower()


def normalize_name(text: str) -> str:
    return text.strip().lower().replace("_", " ")


def option_labels(num_options: int) -> List[str]:
    return [chr(ord("A") + i) for i in range(num_options)]


def build_mcq_prompt(question: str, options: List[str]) -> str:
    labels = option_labels(len(options))
    lines = [
        "Answer the following multiple-choice question.",
        "",
        "Question:",
        question.strip(),
        "",
        "Options:",
    ]
    for label, option in zip(labels, options):
        lines.append(f"{label}. {str(option).strip()}")
    lines.extend(
        [
            "",
            "Please end your response with the final answer in the format \\boxed{X},",
            "where X is a single option letter.",
        ]
    )
    return "\n".join(lines)


def split_name_from_hash(uuid_value: str, seed: int, ratios: Tuple[float, float, float]) -> str:
    train_ratio, dev_ratio, _ = ratios
    key = f"{uuid_value}|{seed}"
    h = hashlib.md5(key.encode("utf-8")).hexdigest()
    score = (int(h[:8], 16) % 10000) / 10000.0

    if score < train_ratio:
        return "train"
    if score < train_ratio + dev_ratio:
        return "dev"
    return "test"


def write_jsonl(records: Iterable[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def list_hierarchy(show_subfields: bool, revision: str) -> None:
    ds = load_dataset(DATASET_ID, split="train", revision=revision)

    discipline_to_fields: Dict[str, Dict[str, Counter]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    field_count = Counter()

    for row in ds:
        discipline = row["discipline"]
        field = row["field"]
        subfield = row.get("subfield", "")
        discipline_to_fields[discipline][field][subfield] += 1
        field_count[field] += 1

    all_subfields = sum(len(counter) for fields in discipline_to_fields.values() for counter in fields.values())
    print(f"dataset: {DATASET_ID}")
    print(f"questions: {len(ds)}")
    print(f"disciplines: {len(discipline_to_fields)}")
    print(f"fields: {len(field_count)}")
    print(f"field-subfield groups: {all_subfields}")
    print()

    for discipline in sorted(discipline_to_fields):
        fields = discipline_to_fields[discipline]
        question_count = sum(sum(counter.values()) for counter in fields.values())
        print(f"[{discipline}] fields={len(fields)} questions={question_count}")
        for field in sorted(fields):
            subfield_counter = fields[field]
            print(
                f"  - {field}: questions={sum(subfield_counter.values())}, "
                f"subfields={len(subfield_counter)}"
            )
            if show_subfields:
                for subfield, count in subfield_counter.most_common():
                    print(f"      * {subfield}: {count}")
        print()


def resolve_field_name(all_fields: List[str], requested: str) -> str:
    target = normalize_name(requested)
    exact = [field for field in all_fields if normalize_name(field) == target]
    if exact:
        return exact[0]

    contains = [field for field in all_fields if target in normalize_name(field)]
    if len(contains) == 1:
        return contains[0]

    raise ValueError(
        f"Cannot resolve field '{requested}'. Available fields: {sorted(all_fields)}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare SuperGPQA split files for domain RFT experiments."
    )
    parser.add_argument("--field", type=str, default="Mechanics", help="Target field name")
    parser.add_argument("--seed", type=int, default=42, help="Split seed")
    parser.add_argument(
        "--revision",
        default=DATASET_REVISION,
        help="Pinned Hugging Face dataset revision",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--dev-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/supergpqa",
        help="Output root directory",
    )
    parser.add_argument(
        "--list-fields",
        action="store_true",
        help="List discipline/field hierarchy and exit",
    )
    parser.add_argument(
        "--show-subfields",
        action="store_true",
        help="When listing fields, also print subfields",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.list_fields:
        list_hierarchy(show_subfields=args.show_subfields, revision=args.revision)
        return

    ratios = (args.train_ratio, args.dev_ratio, args.test_ratio)
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("train/dev/test ratios must sum to 1.0")

    ds = load_dataset(DATASET_ID, split="train", revision=args.revision)
    all_fields = sorted(set(ds["field"]))
    field_name = resolve_field_name(all_fields, args.field)
    field_slug = slugify(field_name)

    selected = [row for row in ds if row["field"] == field_name]
    if not selected:
        raise ValueError(f"No samples found for field '{field_name}'")

    split_records: Dict[str, List[dict]] = {"train": [], "dev": [], "test": []}
    eval_records: Dict[str, List[dict]] = {"train": [], "dev": [], "test": []}

    difficulty_counter = Counter()
    subfield_counter = Counter()
    calc_counter = Counter()

    for row in selected:
        split = split_name_from_hash(row["uuid"], args.seed, ratios)
        prompt = build_mcq_prompt(row["question"], row["options"])
        answer_letter = row["answer_letter"]

        meta = {
            "uuid": row["uuid"],
            "discipline": row["discipline"],
            "field": row["field"],
            "subfield": row.get("subfield", ""),
            "difficulty": row.get("difficulty", ""),
            "is_calculation": row.get("is_calculation", False),
            "answer_text": row.get("answer", ""),
            "dataset": DATASET_ID,
        }

        split_records[split].append(
            {
                "id": row["uuid"],
                "messages": [{"role": "user", "content": prompt}],
                "answer": answer_letter,
                "meta": meta,
            }
        )

        eval_records[split].append(
            {
                "id": row["uuid"],
                "prompt": prompt,
                "ground_truth": answer_letter,
                "metadata": meta,
                "responses": None,
                "judges": None,
            }
        )

        difficulty_counter[row.get("difficulty", "")] += 1
        subfield_counter[row.get("subfield", "")] += 1
        calc_counter[bool(row.get("is_calculation", False))] += 1

    output_root = Path(args.output_dir).expanduser().resolve() / field_slug
    output_root.mkdir(parents=True, exist_ok=True)

    for split in ("train", "dev", "test"):
        write_jsonl(split_records[split], output_root / f"rft_{split}.jsonl")
        write_jsonl(eval_records[split], output_root / f"eval_{split}.jsonl")

    manifest = {
        "dataset": DATASET_ID,
        "dataset_revision": args.revision,
        "field": field_name,
        "field_slug": field_slug,
        "seed": args.seed,
        "split_ratios": {
            "train": args.train_ratio,
            "dev": args.dev_ratio,
            "test": args.test_ratio,
        },
        "counts": {
            "total": len(selected),
            "train": len(split_records["train"]),
            "dev": len(split_records["dev"]),
            "test": len(split_records["test"]),
        },
        "difficulty": dict(difficulty_counter),
        "is_calculation": {str(k): v for k, v in calc_counter.items()},
        "top_subfields": subfield_counter.most_common(20),
    }

    manifest_path = output_root / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("Prepared SuperGPQA domain files:")
    print(f"  field: {field_name}")
    print(f"  output: {output_root}")
    print(f"  total: {manifest['counts']['total']}")
    print(
        f"  split: train={manifest['counts']['train']}, "
        f"dev={manifest['counts']['dev']}, test={manifest['counts']['test']}"
    )
    print(f"  manifest: {manifest_path}")


if __name__ == "__main__":
    main()
