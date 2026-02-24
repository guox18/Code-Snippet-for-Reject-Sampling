#!/usr/bin/env python3
"""Create gbench config with fixed LLM judge for SuperGPQA."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import yaml


DEFAULT_MODEL_PATHS: Dict[str, str] = {
    "qwen2_7b_instruct": "/mnt/shared-storage-user/large-model-center-share-weights/hf_hub/models--Qwen--Qwen2-7B-Instruct/snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c",
    "llama3_1_8b_instruct": "/mnt/shared-storage-user/large-model-center-share-weights/hf_hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/07eb05b21d191a58c577b4a45982fe0c049d0693",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate gbench YAML config for SuperGPQA evaluation."
    )
    parser.add_argument("--input-file", type=str, required=True, help="eval jsonl")
    parser.add_argument("--config-out", type=str, required=True, help="output yaml path")
    parser.add_argument("--base-output-dir", type=str, required=True)
    parser.add_argument(
        "--model-key",
        type=str,
        default="qwen2_7b_instruct",
        choices=sorted(DEFAULT_MODEL_PATHS.keys()),
    )
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--model-name", type=str, default="")
    parser.add_argument("--python-path", type=str, default="")
    parser.add_argument("--conda-env", type=str, default="vllm")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--total-gpus", type=int, default=8)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--judge-max-workers", type=int, default=32)
    parser.add_argument("--judge-api-base", type=str, default="")
    parser.add_argument("--judge-api-key", type=str, default="")
    parser.add_argument("--judge-model", type=str, default="")
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--judge-max-tokens", type=int, default=10)
    parser.add_argument("--template-file", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]
    import sys

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from config import JUDGE_MODEL_CONFIG  # pylint: disable=import-error

    model_path = args.model_path or DEFAULT_MODEL_PATHS[args.model_key]
    model_name = args.model_name or args.model_key

    judge_api_base = args.judge_api_base or JUDGE_MODEL_CONFIG["api_url"]
    judge_api_key = args.judge_api_key or JUDGE_MODEL_CONFIG["api_key"]
    judge_model = args.judge_model or JUDGE_MODEL_CONFIG["model_name"]

    model_config = {
        "name": model_name,
        "model_path": model_path,
        "type": "vllm",
        "conda_env": args.conda_env,
        "tensor_parallel_size": args.tensor_parallel_size,
        "num_samples": args.num_samples,
        "extra_args": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
        },
    }
    if args.python_path:
        model_config["python_path"] = args.python_path

    judge_extra_args = {
        "api_base": judge_api_base,
        "api_key": judge_api_key,
        "judge_model": judge_model,
        "temperature": args.judge_temperature,
        "max_tokens": args.judge_max_tokens,
    }
    if args.template_file:
        judge_extra_args["template_file"] = args.template_file

    config = {
        "base_output_dir": str(Path(args.base_output_dir).expanduser().resolve()),
        "output_dir": None,
        "data": {
            "input_file": str(Path(args.input_file).expanduser().resolve()),
            "parser": None,
        },
        "inference": {
            "total_gpus": args.total_gpus,
            "response_processor": None,
            "models": [model_config],
        },
        "judge": {
            "type": "llm",
            "max_workers": args.judge_max_workers,
            "response_processor": None,
            "extra_args": judge_extra_args,
        },
        "run_data_processing": True,
        "run_inference": True,
        "run_judge": True,
        "run_summary": True,
    }

    output_path = Path(args.config_out).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)

    print(f"Generated gbench config: {output_path}")
    print(f"  model_name: {model_name}")
    print(f"  model_path: {model_path}")
    print(f"  judge_model: {judge_model}")
    print(f"  judge_api_base: {judge_api_base}")


if __name__ == "__main__":
    main()
