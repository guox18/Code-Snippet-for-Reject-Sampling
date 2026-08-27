#!/usr/bin/env python3
"""Build nested r-scaled SFT sets from judge-approved response pools."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List


def read_jsonl(path: Path) -> List[dict]:
    records: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_no}: {exc}") from exc
    return records


def write_jsonl(records: Iterable[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_response_counts(text: str) -> List[int]:
    counts = sorted({int(part.strip()) for part in text.split(",")})
    if not counts or counts[0] <= 0:
        raise ValueError("response counts must be positive integers")
    return counts


def stable_id(source_id: str, response_rank: int, r_bucket: int) -> str:
    payload = f"{source_id}|{response_rank}|{r_bucket}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def make_sample(
    prompt: str,
    response: str,
    source_id: str,
    response_rank: int,
    r_bucket: int,
    output_format: str,
) -> dict:
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    sample = {
        "id": stable_id(source_id, response_rank, r_bucket),
        "source_id": source_id,
        "response_rank": response_rank,
        "r_bucket": r_bucket,
    }
    if output_format == "messages":
        sample["messages"] = messages
    else:
        sample["id_ddm"] = sample.pop("id")
        sample["dialogs"] = messages
    return sample


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert judge-approved complete.jsonl into nested SFT buckets."
    )
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--response-counts", default="1,2,4,8,16,32")
    parser.add_argument("--shuffle-responses", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--format", choices=("messages", "ddm"), default="messages")
    args = parser.parse_args()

    input_path = Path(args.input_file).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    response_counts = parse_response_counts(args.response_counts)
    max_r = max(response_counts)
    rng = random.Random(args.seed)
    items = read_jsonl(input_path)

    kept: List[Dict[str, object]] = []
    dropped_for_short = 0
    for index, item in enumerate(items):
        prompt = item.get("prompt")
        raw_responses = item.get("responses")
        if not isinstance(prompt, str) or not prompt.strip():
            continue
        if not isinstance(raw_responses, list):
            continue
        responses = [r for r in raw_responses if isinstance(r, str) and r.strip()]
        if len(responses) < max_r:
            dropped_for_short += 1
            continue
        if args.shuffle_responses:
            responses = responses.copy()
            rng.shuffle(responses)
        source_id = str(item.get("original_index", item.get("id", index)))
        kept.append({"source_id": source_id, "prompt": prompt, "responses": responses})

    outputs: Dict[str, dict] = {}
    for r_bucket in response_counts:
        output_records = []
        for item in kept:
            for rank, response in enumerate(item["responses"][:r_bucket], start=1):
                output_records.append(
                    make_sample(
                        prompt=str(item["prompt"]),
                        response=str(response),
                        source_id=str(item["source_id"]),
                        response_rank=rank,
                        r_bucket=r_bucket,
                        output_format=args.format,
                    )
                )
        output_path = output_dir / f"r{r_bucket}" / "train.jsonl"
        write_jsonl(output_records, output_path)
        outputs[f"r{r_bucket}"] = {
            "num_prompts": len(kept),
            "num_samples": len(output_records),
            "relative_path": str(output_path.relative_to(output_dir)),
        }

    summary = {
        "input_records": len(items),
        "kept_prompts": len(kept),
        "dropped_for_short": dropped_for_short,
        "response_counts": response_counts,
        "seed": args.seed,
        "shuffle_responses": args.shuffle_responses,
        "format": args.format,
        "outputs": outputs,
    }
    summary_path = output_dir / "conversion_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
