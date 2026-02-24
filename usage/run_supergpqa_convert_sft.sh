#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

FIELD="${FIELD:-Mechanics}"
FIELD_DIR_RAW="${FIELD// /_}"
FIELD_DIR="${FIELD_DIR_RAW,,}"
MODEL_NAME="${MODEL_NAME:-qwen2_5_32b}"

INPUT_FILE="${INPUT_FILE:-${PROJECT_ROOT}/results/supergpqa/${FIELD_DIR}/${MODEL_NAME}/rft/complete.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/results/supergpqa/${FIELD_DIR}/${MODEL_NAME}/sft_sets}"

RESPONSE_COUNTS="${RESPONSE_COUNTS:-1,2,4,8}"
SEED="${SEED:-42}"
SHUFFLE_RESPONSES="${SHUFFLE_RESPONSES:-0}"

CMD=(
  python "${PROJECT_ROOT}/tools/convert_batch_rft_complete_to_sft.py"
  --input-file "$INPUT_FILE"
  --output-dir "$OUTPUT_DIR"
  --response-counts "$RESPONSE_COUNTS"
  --seed "$SEED"
)

if [[ "$SHUFFLE_RESPONSES" == "1" ]]; then
  CMD+=(--shuffle-responses)
fi

echo "Converting complete RFT outputs"
echo "  input: $INPUT_FILE"
echo "  output: $OUTPUT_DIR"
echo "  response_counts: $RESPONSE_COUNTS"

"${CMD[@]}"
