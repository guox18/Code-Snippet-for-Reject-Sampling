#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

FIELD="${FIELD:-Mechanics}"
SEED="${SEED:-42}"
TRAIN_RATIO="${TRAIN_RATIO:-0.70}"
DEV_RATIO="${DEV_RATIO:-0.15}"
TEST_RATIO="${TEST_RATIO:-0.15}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/data/supergpqa}"

python "${PROJECT_ROOT}/tools/prepare_supergpqa_domain.py" \
  --field "$FIELD" \
  --seed "$SEED" \
  --train-ratio "$TRAIN_RATIO" \
  --dev-ratio "$DEV_RATIO" \
  --test-ratio "$TEST_RATIO" \
  --output-dir "$OUTPUT_DIR"
