#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

FIELD="${FIELD:-Chemistry}"
FIELD_DIR_RAW="${FIELD// /_}"
FIELD_DIR="${FIELD_DIR_RAW,,}"

RFT_MODEL_NAME="${RFT_MODEL_NAME:-dv31_local}"
RUN_TAG="${RUN_TAG:-gb32_packon_e8}"
STUDENT_MODEL_TAG="${STUDENT_MODEL_TAG:-qwen2_7b}"
MODEL_KEY="${MODEL_KEY:-qwen2_7b_instruct}"
MODEL_NAME_PREFIX="${MODEL_NAME_PREFIX:-qwen2_7b}"

TRAIN_RUN_ROOT="${TRAIN_RUN_ROOT:-/mnt/shared-storage-user/songdemin/user/guoxu/workspace/budget_assign/model_train/runs/supergpqa_${FIELD_DIR}_${RFT_MODEL_NAME}_${STUDENT_MODEL_TAG}_${RUN_TAG}}"
CHECKPOINT_MANIFEST="${CHECKPOINT_MANIFEST:-${TRAIN_RUN_ROOT}/checkpoint_manifest.tsv}"

EVAL_INPUT_FILE="${EVAL_INPUT_FILE:-${PROJECT_ROOT}/data/supergpqa/${FIELD_DIR}/eval_test.jsonl}"
EVAL_OUTPUT_ROOT="${EVAL_OUTPUT_ROOT:-${PROJECT_ROOT}/results/supergpqa/${FIELD_DIR}/gbench_${RUN_TAG}}"

GBENCH_ROOT="${GBENCH_ROOT:-/mnt/shared-storage-user/songdemin/user/guoxu/workspace/gbench}"
GBENCH_CONDA_ENV="${GBENCH_CONDA_ENV:-mix}"

NUM_SAMPLES="${NUM_SAMPLES:-8}"
TOTAL_GPUS="${TOTAL_GPUS:-8}"
TP_SIZE="${TP_SIZE:-1}"
JUDGE_MAX_WORKERS="${JUDGE_MAX_WORKERS:-256}"

if [[ ! -f "$CHECKPOINT_MANIFEST" ]]; then
  echo "Missing checkpoint manifest: $CHECKPOINT_MANIFEST" >&2
  exit 1
fi

mkdir -p "$EVAL_OUTPUT_ROOT"

tail -n +2 "$CHECKPOINT_MANIFEST" | while IFS=$'\t' read -r R_BUCKET EPOCHS RUN_DIR HF_CKPT; do
  if [[ -z "$R_BUCKET" ]]; then
    continue
  fi

  R_TAG="${R_BUCKET}"

  CKPT_PATHS=()
  if [[ -d "$RUN_DIR" ]] && compgen -G "$RUN_DIR/hf-*" > /dev/null; then
    while IFS= read -r CKPT_PATH; do
      CKPT_PATHS+=("$CKPT_PATH")
    done < <(command ls -1d "$RUN_DIR"/hf-* | sort -t- -k2,2n)
  elif [[ -d "$HF_CKPT" ]]; then
    CKPT_PATHS+=("$HF_CKPT")
  else
    echo "[GBench] skip $R_TAG because no valid checkpoint path (run_dir=$RUN_DIR, hf_ckpt=$HF_CKPT)"
    continue
  fi

  for CKPT_PATH in "${CKPT_PATHS[@]}"; do
    CKPT_NAME="$(basename "$CKPT_PATH")"
    if [[ "$R_TAG" == "origin" ]]; then
      CKPT_TAG="origin"
    else
      CKPT_TAG="${R_TAG}_${CKPT_NAME}"
    fi

    R_OUT_DIR="$EVAL_OUTPUT_ROOT/$CKPT_TAG"
    CONFIG_PATH="$R_OUT_DIR/gbench_config.yaml"
    MODEL_NAME="${MODEL_NAME_PREFIX}_${FIELD_DIR}_${RUN_TAG}_${CKPT_TAG}"

    python "$PROJECT_ROOT/tools/create_gbench_llm_judge_config.py" \
      --input-file "$EVAL_INPUT_FILE" \
      --config-out "$CONFIG_PATH" \
      --base-output-dir "$R_OUT_DIR" \
      --model-key "$MODEL_KEY" \
      --model-name "$MODEL_NAME" \
      --model-path "$CKPT_PATH" \
      --num-samples "$NUM_SAMPLES" \
      --total-gpus "$TOTAL_GPUS" \
      --tensor-parallel-size "$TP_SIZE" \
      --judge-max-workers "$JUDGE_MAX_WORKERS"

    echo "[GBench] $CKPT_TAG"
    echo "  config=$CONFIG_PATH"
    echo "  model_path=$CKPT_PATH"

    (
      cd "$GBENCH_ROOT"
      conda run -n "$GBENCH_CONDA_ENV" python -m gbench.cli run --config "$CONFIG_PATH"
    )
  done
done
