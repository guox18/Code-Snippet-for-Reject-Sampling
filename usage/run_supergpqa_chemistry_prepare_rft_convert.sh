#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

FIELD="${FIELD:-Chemistry}"
MODEL_NAME="${MODEL_NAME:-dv31_local}"

RUN_PREPARE="${RUN_PREPARE:-1}"
RUN_RFT="${RUN_RFT:-1}"
RUN_CONVERT="${RUN_CONVERT:-1}"

# data split
SEED="${SEED:-42}"
TRAIN_RATIO="${TRAIN_RATIO:-0.70}"
DEV_RATIO="${DEV_RATIO:-0.15}"
TEST_RATIO="${TEST_RATIO:-0.15}"

# RFT
RESPONSES_PER_PROMPT="${RESPONSES_PER_PROMPT:-8}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-32}"
EARLY_STOP_ATTEMPTS="${EARLY_STOP_ATTEMPTS:-8}"
NUM_PROMPTS="${NUM_PROMPTS:-0}" # 0 表示使用全部数据
MAX_SUCCESSFUL_OUTPUTS="${MAX_SUCCESSFUL_OUTPUTS:-0}" # 0 表示不限制成功输出的数量

# convert
RESPONSE_COUNTS="${RESPONSE_COUNTS:-1,2,4,8}"

echo "[Chemistry Pipeline]"
echo "  field=$FIELD"
echo "  model_name=$MODEL_NAME"
echo "  run_prepare=$RUN_PREPARE run_rft=$RUN_RFT run_convert=$RUN_CONVERT"

if [[ "$RUN_PREPARE" == "1" ]]; then
  FIELD="$FIELD" \
  SEED="$SEED" \
  TRAIN_RATIO="$TRAIN_RATIO" \
  DEV_RATIO="$DEV_RATIO" \
  TEST_RATIO="$TEST_RATIO" \
  bash "$SCRIPT_DIR/run_supergpqa_prepare.sh"
fi

if [[ "$RUN_RFT" == "1" ]]; then
  FIELD="$FIELD" \
  MODEL_NAME="$MODEL_NAME" \
  RESPONSES_PER_PROMPT="$RESPONSES_PER_PROMPT" \
  MAX_ATTEMPTS="$MAX_ATTEMPTS" \
  EARLY_STOP_ATTEMPTS="$EARLY_STOP_ATTEMPTS" \
  NUM_PROMPTS="$NUM_PROMPTS" \
  MAX_SUCCESSFUL_OUTPUTS="$MAX_SUCCESSFUL_OUTPUTS" \
  bash "$SCRIPT_DIR/run_supergpqa_batch_rft.sh"
fi

if [[ "$RUN_CONVERT" == "1" ]]; then
  FIELD="$FIELD" \
  MODEL_NAME="$MODEL_NAME" \
  RESPONSE_COUNTS="$RESPONSE_COUNTS" \
  bash "$SCRIPT_DIR/run_supergpqa_convert_sft.sh"
fi
