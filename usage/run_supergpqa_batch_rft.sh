#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

FIELD="${FIELD:-Mechanics}"
FIELD_DIR_RAW="${FIELD// /_}"
FIELD_DIR="${FIELD_DIR_RAW,,}"

MODEL_NAME="${MODEL_NAME:-qwen2_5_32b}"
INPUT_FILE="${INPUT_FILE:-${PROJECT_ROOT}/data/supergpqa/${FIELD_DIR}/rft_train.jsonl}"

OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/results/supergpqa/${FIELD_DIR}/${MODEL_NAME}/rft}"
COMPLETE_FILE="${COMPLETE_FILE:-${OUTPUT_DIR}/complete.jsonl}"
PARTIAL_FILE="${PARTIAL_FILE:-${OUTPUT_DIR}/partial.jsonl}"

RESPONSES_PER_PROMPT="${RESPONSES_PER_PROMPT:-8}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-32}"
EARLY_STOP_ATTEMPTS="${EARLY_STOP_ATTEMPTS:-8}"
BATCH_SIZE="${BATCH_SIZE:-512}"
SAVE_FREQUENCY="${SAVE_FREQUENCY:-2000}"
MAX_WORKERS="${MAX_WORKERS:-128}"

NUM_PROMPTS="${NUM_PROMPTS:-0}"
MAX_SUCCESSFUL_OUTPUTS="${MAX_SUCCESSFUL_OUTPUTS:-0}"

OVERWRITE="${OVERWRITE:-1}"
CLEAR_CHECKPOINT="${CLEAR_CHECKPOINT:-1}"

if [[ "$OVERWRITE" == "1" && -d "$OUTPUT_DIR" ]]; then
  rm -rf "$OUTPUT_DIR"
fi
mkdir -p "$OUTPUT_DIR"

CMD=(
  python "${PROJECT_ROOT}/inference_batch-RFT_snippet.py"
  --model_name "$MODEL_NAME"
  --input_file "$INPUT_FILE"
  --output_file "$COMPLETE_FILE"
  --partial_output_file "$PARTIAL_FILE"
  --responses_per_prompt "$RESPONSES_PER_PROMPT"
  --max_attempts "$MAX_ATTEMPTS"
  --early_stop_attempts "$EARLY_STOP_ATTEMPTS"
  --batch_size "$BATCH_SIZE"
  --save_frequency "$SAVE_FREQUENCY"
  --max_workers "$MAX_WORKERS"
  --judge_module "judge_llms.llm_judge_snippet"
  --judge_function "llm_as_judge_function"
  --data_processor_module "tools.data_extractors"
  --prompt_extractor "extract_prompt_from_messages"
  --ground_truth_extractor "extract_ground_truth_dict"
)

if [[ "$NUM_PROMPTS" -gt 0 ]]; then
  CMD+=(--num_prompts "$NUM_PROMPTS")
fi

if [[ "$MAX_SUCCESSFUL_OUTPUTS" -gt 0 ]]; then
  CMD+=(--max_successful_outputs "$MAX_SUCCESSFUL_OUTPUTS")
fi

if [[ "$CLEAR_CHECKPOINT" == "1" ]]; then
  CMD+=(--clear_checkpoint)
fi

echo "Running batch RFT"
echo "  field: $FIELD"
echo "  model: $MODEL_NAME"
echo "  input: $INPUT_FILE"
echo "  complete: $COMPLETE_FILE"
echo "  partial: $PARTIAL_FILE"

"${CMD[@]}"
