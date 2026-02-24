#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

GBENCH_ROOT="${GBENCH_ROOT:-/mnt/shared-storage-user/songdemin/user/guoxu/workspace/gbench}"

FIELD="${FIELD:-Mechanics}"
FIELD_DIR_RAW="${FIELD// /_}"
FIELD_DIR="${FIELD_DIR_RAW,,}"

MODEL_KEY="${MODEL_KEY:-qwen2_7b_instruct}"
NUM_SAMPLES="${NUM_SAMPLES:-8}"
TOTAL_GPUS="${TOTAL_GPUS:-8}"
TP_SIZE="${TP_SIZE:-1}"

INPUT_FILE="${INPUT_FILE:-${PROJECT_ROOT}/data/supergpqa/${FIELD_DIR}/eval_test.jsonl}"
EVAL_OUTPUT_ROOT="${EVAL_OUTPUT_ROOT:-${PROJECT_ROOT}/results/supergpqa/${FIELD_DIR}/gbench/${MODEL_KEY}}"
CONFIG_FILE="${CONFIG_FILE:-${EVAL_OUTPUT_ROOT}/gbench_config.yaml}"

python "${PROJECT_ROOT}/tools/create_gbench_llm_judge_config.py" \
  --input-file "$INPUT_FILE" \
  --config-out "$CONFIG_FILE" \
  --base-output-dir "$EVAL_OUTPUT_ROOT" \
  --model-key "$MODEL_KEY" \
  --num-samples "$NUM_SAMPLES" \
  --total-gpus "$TOTAL_GPUS" \
  --tensor-parallel-size "$TP_SIZE"

echo "Running gbench with LLM judge"
echo "  gbench_root: $GBENCH_ROOT"
echo "  config: $CONFIG_FILE"

cd "$GBENCH_ROOT"
python -m gbench.cli run --config "$CONFIG_FILE"
