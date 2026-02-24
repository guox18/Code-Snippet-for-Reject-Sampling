#!/usr/bin/env python3
"""Convert batch-RFT complete outputs into multiple SFT datasets."""

from __future__ import annotations

import argparse
import json
import random
import uuid
from pathlib import Path
from typing import Dict, List


def read_jsonl(path: Path) -> List[dict]:
    data: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_no}: {exc}") from exc
    return data


def write_jsonl(records: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_response_counts(text: str) -> List[int]:
    counts = []
    for part in text.split(","):
        value = int(part.strip())
        if value <= 0:
            raise ValueError("response counts must be positive integers")
        counts.append(value)
    return sorted(set(counts))


def is_non_empty_response(response: object) -> bool:
    return isinstance(response, str) and bool(response.strip())


def make_ddm_sample(prompt: str, response: str, source_id: str, response_rank: int, r_bucket: int) -> dict:
    return {
        "id_ddm": uuid.uuid4().hex[:20],
        "dialogs": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ],
        "source_id": source_id,
        "response_rank": response_rank,
        "r_bucket": r_bucket,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert complete batch-RFT outputs into r-scaled SFT train sets."
    )
    parser.add_argument("--input-file", type=str, required=True, help="complete.jsonl path")
    parser.add_argument("--output-dir", type=str, required=True, help="output directory")
    parser.add_argument(
        "--response-counts",
        type=str,
        default="1,2,4,8",
        help="comma-separated response counts, e.g. 1,2,4,8",
    )
    parser.add_argument(
        "--shuffle-responses",
        action="store_true",
        help="shuffle responses within each prompt before slicing",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_path = Path(args.input_file).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    response_counts = parse_response_counts(args.response_counts)
    max_r = max(response_counts)

    items = read_jsonl(input_path)
    rng = random.Random(args.seed)

    kept_records: List[Dict[str, object]] = []
    dropped_for_short = 0

    for item in items:
        prompt = item.get("prompt", "")
        if not isinstance(prompt, str) or not prompt.strip():
            continue

        raw_responses = item.get("responses", [])
        if not isinstance(raw_responses, list):
            continue

        responses = [resp for resp in raw_responses if is_non_empty_response(resp)]
        if len(responses) < max_r:
            dropped_for_short += 1
            continue

        if args.shuffle_responses:
            rng.shuffle(responses)

        source_id = str(item.get("original_index", item.get("id", "")))
        kept_records.append(
            {
                "source_id": source_id,
                "prompt": prompt,
                "responses": responses,
            }
        )

    summary = {
        "input_file": str(input_path),
        "total_records": len(items),
        "kept_prompts": len(kept_records),
        "dropped_for_short": dropped_for_short,
        "response_counts": response_counts,
        "max_r_required": max_r,
        "seed": args.seed,
        "shuffle_responses": args.shuffle_responses,
        "outputs": {},
    }

    for r in response_counts:
        output_records: List[dict] = []
        for item in kept_records:
            prompt = str(item["prompt"])
            responses = list(item["responses"])
            selected = responses[:r]
            for idx, response in enumerate(selected, start=1):
                output_records.append(
                    make_ddm_sample(
                        prompt=prompt,
                        response=response,
                        source_id=str(item["source_id"]),
                        response_rank=idx,
                        r_bucket=r,
                    )
                )

        out_path = output_dir / f"r{r}" / "train.jsonl"
        write_jsonl(output_records, out_path)
        summary["outputs"][f"r{r}"] = {
            "path": str(out_path),
            "num_samples": len(output_records),
            "num_prompts": len(kept_records),
        }
        print(f"r={r}: prompts={len(kept_records)}, samples={len(output_records)}, path={out_path}")

    summary_path = output_dir / "conversion_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()
