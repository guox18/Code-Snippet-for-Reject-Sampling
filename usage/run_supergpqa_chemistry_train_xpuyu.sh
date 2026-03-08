#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

FIELD="${FIELD:-Chemistry}"
FIELD_DIR_RAW="${FIELD// /_}"
FIELD_DIR="${FIELD_DIR_RAW,,}"

RFT_MODEL_NAME="${RFT_MODEL_NAME:-dv31_local}"
SFT_DATA_ROOT="${SFT_DATA_ROOT:-${PROJECT_ROOT}/results/supergpqa/${FIELD_DIR}/${RFT_MODEL_NAME}/sft_sets}"

XPUYU_ROOT="${XPUYU_ROOT:-/mnt/shared-storage-user/songdemin/user/guoxu/workspace/budget_assign/model_train/xpuyu}"

STUDENT_MODEL_TAG="${STUDENT_MODEL_TAG:-qwen2_7b}"
MODEL_PATH="${MODEL_PATH:-/mnt/shared-storage-user/songdemin/user/guoxu/public/hf_hub/models/models--Qwen--Qwen2-7B-Instruct/snapshots/6ddb532fa75db9a1269de86eaa579818eb39743a}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-qwen2}"

PACKING_MODE="${PACKING_MODE:-on}"  # on/off
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
NUM_GPUS="${NUM_GPUS:-8}"
MAX_LENGTH="${MAX_LENGTH:-4096}"

EPOCHS_R1="${EPOCHS_R1:-8}"
EPOCHS_R2="${EPOCHS_R2:-8}"
EPOCHS_R4="${EPOCHS_R4:-8}"
EPOCHS_R8="${EPOCHS_R8:-8}"
EPOCHS_R16="${EPOCHS_R16:-8}"
EPOCHS_R32="${EPOCHS_R32:-8}"

# HF checkpoint policy by response bucket
HF_INTERVAL_R1="${HF_INTERVAL_R1:--1}"
HF_INTERVAL_R2="${HF_INTERVAL_R2:-0.5}"
HF_INTERVAL_R4="${HF_INTERVAL_R4:-0.25}"
HF_INTERVAL_R8="${HF_INTERVAL_R8:-0.125}"
HF_INTERVAL_R16="${HF_INTERVAL_R16:-0.0625}"
HF_INTERVAL_R32="${HF_INTERVAL_R32:-0.03125}"

LR="${LR:-5e-6}"
LR_MIN="${LR_MIN:-5e-7}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.1}"
SEED="${SEED:-42}"
TRACKING="${TRACKING:-None}"

RUN_TAG="${RUN_TAG:-gb32_packon_e8}"
TRAIN_RUN_ROOT="${TRAIN_RUN_ROOT:-/mnt/shared-storage-user/songdemin/user/guoxu/workspace/budget_assign/model_train/runs/supergpqa_${FIELD_DIR}_${RFT_MODEL_NAME}_${STUDENT_MODEL_TAG}_${RUN_TAG}}"
MANIFEST_PATH="${MANIFEST_PATH:-${TRAIN_RUN_ROOT}/checkpoint_manifest.tsv}"

RESPONSE_COUNTS="${RESPONSE_COUNTS:-1,2,4,8}"
INCLUDE_ORIGIN_ROW="${INCLUDE_ORIGIN_ROW:-1}"
ORIGIN_TAG="${ORIGIN_TAG:-origin}"
ORIGIN_MODEL_PATH="${ORIGIN_MODEL_PATH:-$MODEL_PATH}"

mkdir -p "$TRAIN_RUN_ROOT"

if [[ "$PACKING_MODE" == "on" ]]; then
  PACK_ARGS=(--dset-pack-level expand_soft --global-pack)
else
  PACK_ARGS=()
fi

IFS=',' read -r -a R_LIST <<< "$RESPONSE_COUNTS"

echo -e "r\tepochs\trun_dir\thf_ckpt" > "$MANIFEST_PATH"
if [[ "$INCLUDE_ORIGIN_ROW" == "1" ]]; then
  echo -e "${ORIGIN_TAG}\t0\tNA\t${ORIGIN_MODEL_PATH}" >> "$MANIFEST_PATH"
fi

export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="$XPUYU_ROOT/interntrain:$XPUYU_ROOT:$XPUYU_ROOT/_xtuner"

TRACKING_ARGS=()
if [[ "$TRACKING" != "None" && -n "$TRACKING" ]]; then
  TRACKING_ARGS=(--tracking "$TRACKING")
fi

for R in "${R_LIST[@]}"; do
  R="${R// /}"
  case "$R" in
    1)
      EPOCHS="$EPOCHS_R1"
      HF_INTERVAL="$HF_INTERVAL_R1"
      ;;
    2)
      EPOCHS="$EPOCHS_R2"
      HF_INTERVAL="$HF_INTERVAL_R2"
      ;;
    4)
      EPOCHS="$EPOCHS_R4"
      HF_INTERVAL="$HF_INTERVAL_R4"
      ;;
    8)
      EPOCHS="$EPOCHS_R8"
      HF_INTERVAL="$HF_INTERVAL_R8"
      ;;
    16)
      EPOCHS="$EPOCHS_R16"
      HF_INTERVAL="$HF_INTERVAL_R16"
      ;;
    32)
      EPOCHS="$EPOCHS_R32"
      HF_INTERVAL="$HF_INTERVAL_R32"
      ;;
    *)
      echo "Unsupported response bucket: r$R, write NA and continue" >&2
      echo -e "r$R\t0\tNA\tNA" >> "$MANIFEST_PATH"
      continue
      ;;
  esac

  DATASET_PATH="$SFT_DATA_ROOT/r${R}/train.jsonl"
  WORK_DIR_BASE="$TRAIN_RUN_ROOT/r${R}"
  mkdir -p "$WORK_DIR_BASE"

  if [[ ! -f "$DATASET_PATH" ]]; then
    echo "Missing dataset file: $DATASET_PATH, write NA and continue" >&2
    echo -e "r$R\t0\tNA\tNA" >> "$MANIFEST_PATH"
    continue
  fi

  echo "[Train] r$R"
  echo "  dataset=$DATASET_PATH"
  echo "  epochs=$EPOCHS"
  echo "  packing_mode=$PACKING_MODE"
  echo "  global_batch_size=$GLOBAL_BATCH_SIZE"
  echo "  hf_interval=$HF_INTERVAL"

  (
    cd "$XPUYU_ROOT"
    /usr/local/bin/torchrun \
      --nproc-per-node="$NUM_GPUS" \
      --master_addr=localhost \
      --master_port=6000 \
      --nnodes=1 \
      --node_rank=0 \
      -m xpuyu.tools.sft \
      --llm "$MODEL_PATH" \
      --chat-template "$CHAT_TEMPLATE" \
      --ep-size 1 \
      --sp-size 1 \
      --dset-file-types .jsonl \
      --dset-formats processed \
      --dset-cache-dir "$WORK_DIR_BASE/cache" \
      --num-workers 1 \
      "${PACK_ARGS[@]}" \
      --max-length "$MAX_LENGTH" \
      --mirco-batch-size "$MICRO_BATCH_SIZE" \
      --group-by-length \
      --global-batch-size "$GLOBAL_BATCH_SIZE" \
      --lr "$LR" \
      --lr-min "$LR_MIN" \
      --wd "$WEIGHT_DECAY" \
      --work-dir "$WORK_DIR_BASE" \
      --log-interval 10 \
      --seed "$SEED" \
      "${TRACKING_ARGS[@]}" \
      --intra-layer-micro-batch 1 \
      --use-fa3 \
      --hf-interval "$HF_INTERVAL" \
      --checkpoint-interval 0 \
      --datasets "$DATASET_PATH" \
      --epochs "$EPOCHS" \
      --checkpoint-max-keep 10
  )

  RUN_DIR="NA"
  HF_CKPT="NA"

  if command ls -1dt "$WORK_DIR_BASE"/20* >/dev/null 2>&1; then
    RUN_DIR="$(command ls -1dt "$WORK_DIR_BASE"/20* | head -n 1)"
    if command ls -1d "$RUN_DIR"/hf-* >/dev/null 2>&1; then
      HF_CKPT="$(command ls -1d "$RUN_DIR"/hf-* | sort -t- -k2,2n | tail -n 1)"
    fi
  fi

  echo -e "r$R\t$EPOCHS\t$RUN_DIR\t$HF_CKPT" >> "$MANIFEST_PATH"
done

echo "checkpoint manifest: $MANIFEST_PATH"
